"""The Imaging Source camera through IC Imaging Control 4 (`imagingcontrol4` on PyPI).

Needs the IC4 GenTL driver for USB3 Vision cameras (installed on this PC). No DLLs in this folder.

    with Camera(exposure_us=90909, gain_db=6.0) as cam:
        img = cam.snap()          # 2D uint16 array, top row first

The camera is software triggered: it sits idle until snap(), then exposes one frame. So a frame never
contains light from before the snap() call, and there are no old frames to discard.
"""
import queue

import imagingcontrol4 as ic4

_library_ready = False


def _init_library():
    global _library_ready
    if not _library_ready:
        ic4.Library.init()
        _library_ready = True


def list_cameras():
    """[(model, serial), ...] of connected cameras."""
    _init_library()
    return [(d.model_name, d.serial) for d in ic4.DeviceEnum.devices()]


class _FrameListener(ic4.QueueSinkListener):
    """Hands each arriving frame from IC4's sink thread to the main thread."""

    def __init__(self):
        self.frames = queue.Queue()

    def sink_connected(self, sink, image_type, min_buffers_required):
        return True    # accept the stream; the sink allocates its own buffers

    def frames_queued(self, sink):
        while (buf := sink.try_pop_output_buffer()) is not None:
            self.frames.put(buf)


class Camera:
    """16-bit mono camera with manual exposure and gain, software triggered.

    exposure_us / gain_db left as None keep whatever the camera currently has."""

    def __init__(self, model="DMK 33UX546", serial=None, exposure_us=None, gain_db=None):
        _init_library()
        matches = [d for d in ic4.DeviceEnum.devices()
                   if d.model_name == model and (serial is None or d.serial == serial)]
        if not matches:
            raise RuntimeError(f"camera {model} {serial or ''} not found; connected: {list_cameras()}")
        self.grabber = ic4.Grabber()
        self.grabber.device_open(matches[0])
        self.props = self.grabber.device_property_map

        # pixel format can only change while the stream is stopped
        self.props.set_value(ic4.PropId.PIXEL_FORMAT, ic4.PixelFormat.Mono16)
        self.props.set_value(ic4.PropId.EXPOSURE_AUTO, "Off")
        self.props.set_value(ic4.PropId.GAIN_AUTO, "Off")
        if exposure_us is not None:
            self.exposure_us = exposure_us
        if gain_db is not None:
            self.gain_db = gain_db

        # expose only on TRIGGER_SOFTWARE, sent by _grab()
        self.props.try_set_value(ic4.PropId.TRIGGER_SELECTOR, "FrameStart")
        self.props.set_value(ic4.PropId.TRIGGER_MODE, "On")
        self.listener = _FrameListener()
        self.sink = ic4.QueueSink(self.listener, accepted_pixel_formats=[ic4.PixelFormat.Mono16])
        self.grabber.stream_setup(self.sink)

    # exposure and gain can change while streaming
    @property
    def exposure_us(self):
        return self.props.get_value_float(ic4.PropId.EXPOSURE_TIME)

    @exposure_us.setter
    def exposure_us(self, value):
        self.props.set_value(ic4.PropId.EXPOSURE_TIME, float(value))

    @property
    def gain_db(self):
        return self.props.get_value_float(ic4.PropId.GAIN)

    @gain_db.setter
    def gain_db(self, value):
        self.props.set_value(ic4.PropId.GAIN, float(value))

    def _drop_frames(self):
        """Release frames nobody collected, e.g. one that arrived after its snap() timed out."""
        while True:
            try:
                self.listener.frames.get_nowait().release()
            except queue.Empty:
                return

    def _grab(self, timeout_ms=None):
        """Trigger one exposure and return its ImageBuffer; the caller releases it."""
        if timeout_ms is None:
            timeout_ms = self.exposure_us / 1000 + 2000    # exposure, plus ample time for readout and USB
        self._drop_frames()
        self.props.execute_command(ic4.PropId.TRIGGER_SOFTWARE)
        try:
            return self.listener.frames.get(timeout=timeout_ms / 1000)
        except queue.Empty:
            raise TimeoutError(f"no frame within {timeout_ms:.0f} ms of the trigger "
                               f"(exposure {self.exposure_us / 1000:.3f} ms)") from None

    @staticmethod
    def _to_array(buf):
        img = buf.numpy_copy()
        return img[..., 0] if img.ndim == 3 else img

    def snap(self, discard=0, timeout_ms=None):
        """Expose one frame now and return it as a 2D uint16 array.

        discard: frames to expose and throw away first. Not needed to flush old frames (there are none)."""
        for _ in range(discard):
            self._grab(timeout_ms).release()
        buf = self._grab(timeout_ms)
        try:
            return self._to_array(buf)
        finally:
            buf.release()

    def snap_png(self, path, discard=0, timeout_ms=None):
        """Expose one frame now and save it as a 16-bit grayscale PNG with the camera library's
        own writer. Returns the frame as a 2D uint16 array too, e.g. for checking its maximum."""
        for _ in range(discard):
            self._grab(timeout_ms).release()
        buf = self._grab(timeout_ms)
        try:
            buf.save_as_png(str(path))
            return self._to_array(buf)
        finally:
            buf.release()

    def settings(self):
        """Settings as read back from the camera, for run metadata."""
        info = self.grabber.device_info
        return {
            "model": info.model_name,
            "serial": info.serial,
            "pixel_format": self.props.get_value_str(ic4.PropId.PIXEL_FORMAT),
            "width": self.props.get_value_int(ic4.PropId.WIDTH),
            "height": self.props.get_value_int(ic4.PropId.HEIGHT),
            "exposure_us": self.exposure_us,
            "gain_db": self.gain_db,
            "trigger_mode": self.props.get_value_str(ic4.PropId.TRIGGER_MODE),
        }

    def close(self):
        if self.grabber.is_streaming:
            self.grabber.stream_stop()
        self._drop_frames()
        if self.grabber.is_device_open:
            self.props.try_set_value(ic4.PropId.TRIGGER_MODE, "Off")    # so other software sees live video
            self.grabber.device_close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

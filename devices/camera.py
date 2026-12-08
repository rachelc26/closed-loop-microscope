"""The Imaging Source camera through IC Imaging Control 4 (`imagingcontrol4` on PyPI).

Needs the IC4 GenTL driver for USB3 Vision cameras (installed on this PC). No DLLs in this folder.

    with Camera(exposure_us=90909, gain_db=6.0) as cam:
        img = cam.snap()          # 2D uint16 array, top row first
"""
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


class Camera:
    """16-bit mono camera with manual exposure and gain.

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

        self.sink = ic4.SnapSink(accepted_pixel_formats=[ic4.PixelFormat.Mono16])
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

    def snap(self, discard=0, timeout_ms=None):
        """Return the next frame as a 2D uint16 array.

        discard: frames to throw away first, e.g. 1 after changing exposure so the
        returned frame was fully exposed with the new setting."""
        if timeout_ms is None:
            timeout_ms = int(3 * self.exposure_us / 1000) + 1000
        for _ in range(discard):
            self.sink.snap_single(timeout_ms).release()
        buf = self.sink.snap_single(timeout_ms)
        img = buf.numpy_copy()
        buf.release()
        return img[..., 0] if img.ndim == 3 else img

    def snap_png(self, path, discard=0, timeout_ms=None):
        """Snap the next frame and save it as a 16-bit grayscale PNG with the camera library's
        own writer. Returns the frame as a 2D uint16 array too, e.g. for checking its maximum."""
        if timeout_ms is None:
            timeout_ms = int(3 * self.exposure_us / 1000) + 1000
        for _ in range(discard):
            self.sink.snap_single(timeout_ms).release()
        buf = self.sink.snap_single(timeout_ms)
        buf.save_as_png(str(path))
        img = buf.numpy_copy()
        buf.release()
        return img[..., 0] if img.ndim == 3 else img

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
        }

    def close(self):
        if self.grabber.is_streaming:
            self.grabber.stream_stop()
        if self.grabber.is_device_open:
            self.grabber.device_close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

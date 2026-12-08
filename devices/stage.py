"""Thorlabs KCube z stage through pylablib.

pylablib talks to the KCube's FTDI chip (ftd2xx.dll, in System32), so the Kinesis
software and its DLL folder are not needed.

    with ZStage() as stage:
        stage.move_to(4.1, settle_s=1.0)    # mm
"""
import time

from pylablib.devices import Thorlabs


def list_stages():
    """[(serial, description), ...] of connected Thorlabs Kinesis devices."""
    return Thorlabs.list_kinesis_devices()


class ZStage:
    # steps per mm, velocity and acceleration scales for the Z812 actuator
    Z812_SCALE = (34555, 767367, 261)

    def __init__(self, serial="27266403", scale=Z812_SCALE):
        self.serial = serial
        self.scale = scale
        self.motor = Thorlabs.KinesisMotor(serial, scale=scale)

    @property
    def position(self):
        """Current position in mm."""
        return self.motor.get_position()

    def move_to(self, z_mm, settle_s=0.0):
        """Move, wait until stopped, wait settle_s for vibration to die down; return the position reached."""
        self.motor.move_to(z_mm)
        self.motor.wait_for_stop()
        time.sleep(settle_s)
        return self.position

    def stop(self):
        self.motor.stop()

    def settings(self):
        return {"serial": self.serial, "scale": list(self.scale), "position_mm": self.position}

    def close(self):
        self.motor.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *exc):
        try:
            if exc_type is not None:
                self.stop()     # crash or Ctrl+C mid-move: halt the stage
        finally:
            self.close()

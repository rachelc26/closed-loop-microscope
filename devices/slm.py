r"""Meadowlark SLM through the Blink OverDrive Plus SDK (Blink_C_wrapper.dll from the Blink install).

Same calls and arguments as autorefocus_v3.py. The LUT and wavefront correction (WFC) are always loaded.

In other scripts:
    from devices.slm import SLM, load_mask
    with SLM() as slm:                  # default LUT/WFC below; pass lut_path=/wfc_path= to use others
        slm.show(mask)                  # uint8 (1152, 1920); the WFC is added before writing
        slm.show_file("x.bmp")          # same, loading the mask from an 8-bit image file

From the command line (run from the project root):
    uv run python -m devices.slm path\to\mask.bmp                  # show one mask, hold until Enter
    uv run python -m devices.slm masks\*.bmp --interval-s 0.5      # step through several
    uv run python -m devices.slm --blank                            # all-zero mask (WFC only), to test the SLM

Building masks (defocus, tilt, ...) is not done here: experiments or refocus_helpers make the array, this shows it.
"""
import argparse
import ctypes
import glob
import time
from pathlib import Path

import numpy as np
from PIL import Image

BLINK_DIR = Path(r"C:\Program Files\Meadowlark Optics\Blink OverDrive Plus")
BOARD = 1
SHAPE = (1152, 1920)   # rows, cols
DEFAULT_LUT = BLINK_DIR / "LUT Files" / "slm5439_at635.LUT"
DEFAULT_WFC = BLINK_DIR / "WFC Files" / "SLM5439.bmp"


def load_mask(path, shape=SHAPE):
    """Read an image file (BMP, PNG, ...) as a uint8 grayscale mask and check it covers the full SLM."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"mask file not found: {path}")
    mask = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    if mask.shape != tuple(shape):
        raise ValueError(f"mask {path} is {mask.shape}, SLM is {tuple(shape)}")
    return mask


class SLM:
    shape = SHAPE

    def __init__(self, lut_path=DEFAULT_LUT, wfc_path=DEFAULT_WFC, sdk_path=BLINK_DIR / "SDK" / "Blink_C_wrapper.dll"):
        self.lut_path, self.wfc_path = str(lut_path), str(wfc_path)
        for kind, path in (("LUT", self.lut_path), ("WFC", self.wfc_path)):   # check before opening the SDK
            if not Path(path).exists():
                raise FileNotFoundError(f"{kind} file not found: {path}")
        # uint16 so the addition in show() doesn't wrap before its own mod 256
        self.wfc = load_mask(self.wfc_path).astype(np.uint16)
        self.current = None   # last mask shown (before the WFC), for metadata
        self._sdk_open = False
        self.blink = b = ctypes.WinDLL(str(sdk_path))
        b.Create_SDK.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_int),
                                 ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
        b.Write_image.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        b.Write_image.restype = ctypes.c_int
        b.Load_LUT_file.argtypes = [ctypes.c_int, ctypes.c_char_p]
        b.Load_LUT_file.restype = ctypes.c_int
        b.Get_last_error_message.argtypes = []
        b.Get_last_error_message.restype = ctypes.c_char_p

        n_boards, ok = ctypes.c_uint(0), ctypes.c_int(0)
        b.Create_SDK(12, ctypes.byref(n_boards), ctypes.byref(ok), 1, 1, 0, 20, b"")
        if ok.value == 0:
            raise RuntimeError(f"SLM SDK construction failed: {self.last_error()}")
        self._sdk_open = True
        self.n_boards = n_boards.value
        if self.n_boards < 1:   # e.g. "DeviceValidate Failed": the PCIe card is not open (driver missing or SLM off)
            self.close()
            raise RuntimeError("no SLM board found: check that the SLM is powered and that Device Manager shows "
                               "'SLM P1920' (driver: SLMP1920_MSI.inf in the Blink install folder)")

        if b.Load_LUT_file(BOARD, self.lut_path.encode()) != 0:
            msg = self.last_error()
            self.close()
            raise RuntimeError(f"LUT load failed: {msg}")

    def last_error(self):
        msg = self.blink.Get_last_error_message()
        return msg.decode() if msg else ""

    def show(self, mask, timeout_ms=5000):
        """Write a uint8 phase mask, with the wavefront correction added (mod 256)."""
        mask = np.asarray(mask)
        if mask.shape != self.shape:
            raise ValueError(f"mask shape {mask.shape}, SLM is {self.shape}")
        corrected = (mask.astype(np.uint16) + self.wfc) % 256
        flat = np.ascontiguousarray(corrected, dtype=np.uint8).ravel()
        result = self.blink.Write_image(BOARD, flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                                        flat.size, 0, 0, timeout_ms)
        if result == -1:   # Meadowlark's examples treat -1 as a failed DMA write
            raise RuntimeError(f"SLM write failed: {self.last_error()}")
        self.current = mask
        return result

    def show_file(self, path, timeout_ms=5000):
        """Load a mask image (see load_mask) and show it. Returns the mask array (before the WFC)."""
        mask = load_mask(path, self.shape)
        self.show(mask, timeout_ms)
        return mask

    def settings(self):
        return {"lut_path": self.lut_path, "wfc_path": self.wfc_path, "shape": list(self.shape)}

    def close(self):
        if self._sdk_open:
            self.blink.Delete_SDK()
            self._sdk_open = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    # Command-line examples, run from e:\hardware_stuff:
    #   uv run python -m devices.slm --blank                                  # all-zero mask (WFC only): SLM test
    #   uv run python -m devices.slm C:\path\to\mask.bmp                     # show one mask, hold until Enter
    #   uv run python -m devices.slm C:\path\to\masks\*.bmp --interval-s 0.5 # step through masks, 0.5 s each
    #   uv run python -m devices.slm mask_a.bmp mask_b.bmp --loops 3          # cycle two masks 3 times (Enter)
    #   uv run python -m devices.slm mask.bmp --lut other.LUT --wfc other.bmp # non-default LUT / WFC files
    #   uv run python -m devices.slm --help                                   # all options
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("masks", nargs="*", help="mask image file(s), 8-bit grayscale 1152x1920; wildcards allowed")
    parser.add_argument("--blank", action="store_true", help="show an all-zero mask (WFC only) instead of files")
    parser.add_argument("--lut", default=str(DEFAULT_LUT), help="LUT file (default: %(default)s)")
    parser.add_argument("--wfc", default=str(DEFAULT_WFC), help="wavefront correction image (default: %(default)s)")
    parser.add_argument("--interval-s", type=float, default=None,
                        help="seconds per mask; if omitted, press Enter to advance")
    parser.add_argument("--loops", type=int, default=1, help="times to repeat the mask sequence (default: 1)")
    args = parser.parse_args()

    paths = sorted(p for pattern in args.masks for p in (glob.glob(pattern) or [pattern]))
    if args.blank:
        masks = [("blank", np.zeros(SHAPE, dtype=np.uint8))]
    elif paths:
        masks = [(p, load_mask(p)) for p in paths]   # load all first so a bad file fails before the SLM opens
    else:
        parser.error("give mask file(s) or --blank")

    with SLM(lut_path=args.lut, wfc_path=args.wfc) as slm:
        print(f"SLM ready ({slm.n_boards} board(s)): {slm.settings()}")
        for loop in range(args.loops):
            for ii, (name, mask) in enumerate(masks):
                slm.show(mask)
                print(f" mask {ii + 1} / {len(masks)} (loop {loop + 1}): {name}")
                if args.interval_s is not None:
                    time.sleep(args.interval_s)
                else:
                    input("  press Enter for the next mask (or to close)...")
    print("SLM closed.")

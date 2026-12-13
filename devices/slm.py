r"""Meadowlark SLM through the Blink OverDrive Plus SDK (Blink_C_wrapper.dll from the Blink install).

From phase to SLM:
  1. slm_grid()      pupil coordinates at SLM resolution (nothing is upsampled)
  2. utils.optics    each phase component in rad on that grid (edof, tilt, defocus, ...)
  3. build_phase()   sum of the components, and of saved .bmp masks if any
  4. wrap()          wrap the sum once to 8 bits, 256 levels per 2 pi: this is the mask, and what is saved as .bmp
     SLM.show()      add the wavefront correction (WFC, also 256 levels per 2 pi) mod 256 and write it. The SDK
                     applies the LUT (level -> drive value, loaded when the SLM opens) on the way to the SLM.

In other scripts:
    from devices.slm import SLM, build_mask
    mask = build_mask({"edof": {"weights": w}, "tilt": {"t": 25}, "defocus": {"dz_um": -75}})   # steps 1-4
    mask = build_mask({"defocus": {"dz_um": 20}}, files=["a.bmp"])                              # saved mask + defocus
    with SLM() as slm:                  # default LUT/WFC from config.toml; pass lut_path=/wfc_path= to use others
        slm.show(mask)                  # uint8 (1152, 1920)
        slm.show_file("x.bmp")          # same, from an 8-bit image file

From the command line (run from the project root):
    uv run python -m devices.slm path\to\mask.bmp                  # show one mask, hold until Enter
    uv run python -m devices.slm masks\*.bmp --interval-s 0.5      # step through several
    uv run python -m devices.slm --blank                            # flat mask (WFC only), to test the SLM
    uv run python -m devices.slm mask.bmp --defocus-um 50           # mask + 50 um of SLM defocus

LUT/WFC paths, SLM shape and ratio are read from config.toml at the repo root.
"""
import argparse
import ctypes
import glob
import time
import tomllib
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from utils.optics import OPTICS, PHASES, pupil_grid

with open(Path(__file__).resolve().parent.parent / "config.toml", "rb") as f:
    _slm = tomllib.load(f)["slm"]
BLINK_DIR = Path(_slm["blink_dir"])
BOARD = _slm["board"]
SHAPE = tuple(_slm["shape"])   # rows, cols
FIELD = 2 * round(OPTICS["N"] * _slm["ratio"] / 2)   # SLM pixels across the full sim field (sets the pupil size)
DEFAULT_LUT = BLINK_DIR / _slm["lut"]   # an absolute path in the config replaces BLINK_DIR
DEFAULT_WFC = BLINK_DIR / _slm["wfc"]
LEVELS = 256                   # 8-bit levels per 2 pi


# ── Phase -> 8-bit mask ──
@lru_cache
def slm_grid():
    """Pupil grid (utils.optics.Grid) at SLM resolution, centred on the SLM."""
    return pupil_grid(SHAPE, FIELD)


def build_phase(design={}, files=()):
    """Sum of phases in rad on the SLM grid, unwrapped.

    design: {component: params}, e.g. {"edof": {"weights": w}, "tilt": {"t": 25}}; names as in utils.optics.PHASES.
    files: list of saved mask images to add.
    With neither, the phase is 0 everywhere (a flat mask)."""
    total = torch.zeros(SHAPE, dtype=torch.float64)
    for name, params in design.items():
        total += PHASES[name](slm_grid(), **params)
    for path in files:
        total += load_phase(path)
    return total


def wrap(phase):
    """Wrap a phase (rad, SLM grid) to a uint8 mask, LEVELS per 2 pi; 0 outside the pupil.
    Phase 0 is level 128 (a constant offset, as in the earlier mask scripts)."""
    levels = torch.round((phase + torch.pi) / (2 * torch.pi) * LEVELS) % LEVELS
    return (levels * slm_grid().aperture).numpy().astype(np.uint8)


def build_mask(design={}, files=()):
    """uint8 SLM mask of a design and/or saved masks (see build_phase)."""
    return wrap(build_phase(design, files))


# ── Files ──
def save_bmp(mask, path):
    """Save a uint8 SLM image as an 8-bit grayscale .bmp."""
    Image.fromarray(np.asarray(mask, dtype=np.uint8)).save(path)


def load_mask(path, shape=SHAPE):
    """Read an image file (BMP, PNG, ...) as a uint8 grayscale mask and check it covers the full SLM."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"mask file not found: {path}")
    mask = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    if mask.shape != tuple(shape):
        raise ValueError(f"mask {path} is {mask.shape}, SLM is {tuple(shape)}")
    return mask


def load_phase(path):
    """A saved mask back as phase in rad (undoes wrap), so that other phases can be added to it."""
    return torch.from_numpy(load_mask(path).astype(np.float64)) * (2 * torch.pi / LEVELS) - torch.pi


class SLM:
    shape = SHAPE

    def __init__(self, lut_path=DEFAULT_LUT, wfc_path=DEFAULT_WFC, sdk_path=BLINK_DIR / "SDK" / "Blink_C_wrapper.dll"):
        self.lut_path, self.wfc_path = str(lut_path), str(wfc_path)
        for kind, path in (("LUT", self.lut_path), ("WFC", self.wfc_path)):   # check before opening the SDK
            if not Path(path).exists():
                raise FileNotFoundError(f"{kind} file not found: {path}")
        self.wfc = load_mask(self.wfc_path)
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

        # The LUT is applied by the SLM from here on, to every image Write_image sends
        if b.Load_LUT_file(BOARD, self.lut_path.encode()) != 0:
            msg = self.last_error()
            self.close()
            raise RuntimeError(f"LUT load failed: {msg}")

    def last_error(self):
        msg = self.blink.Get_last_error_message()
        return msg.decode() if msg else ""

    def show(self, mask, timeout_ms=5000):
        """Write a uint8 mask (see wrap) with the WFC added mod 256; the SDK then applies the LUT."""
        mask = np.asarray(mask, dtype=np.uint8)
        if mask.shape != self.shape:
            raise ValueError(f"mask shape {mask.shape}, SLM is {self.shape}")
        flat = np.ascontiguousarray(mask + self.wfc).ravel()   # uint8 + uint8 overflows at 256 = 2 pi: the wrap we want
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
    #   uv run python -m devices.slm --blank                                  # flat mask (WFC only): SLM test
    #   uv run python -m devices.slm C:\path\to\mask.bmp                     # show one mask, hold until Enter
    #   uv run python -m devices.slm C:\path\to\masks\*.bmp --interval-s 0.5 # step through masks, 0.5 s each
    #   uv run python -m devices.slm mask_a.bmp mask_b.bmp --loops 3          # cycle two masks 3 times (Enter)
    #   uv run python -m devices.slm mask.bmp --lut other.LUT --wfc other.bmp # non-default LUT / WFC files
    #   uv run python -m devices.slm mask.bmp --defocus-um 50                 # mask + 50 um defocus
    #   uv run python -m devices.slm mask_a.bmp mask_b.bmp --combine          # show the sum of the masks
    #   uv run python -m devices.slm --help                                   # all options
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("masks", nargs="*", help="mask image file(s), 8-bit grayscale 1152x1920; wildcards allowed")
    parser.add_argument("--blank", action="store_true", help="show a flat mask (WFC only) instead of files")
    parser.add_argument("--lut", default=str(DEFAULT_LUT), help="LUT file (default: %(default)s)")
    parser.add_argument("--wfc", default=str(DEFAULT_WFC), help="wavefront correction image (default: %(default)s)")
    parser.add_argument("--interval-s", type=float, default=None,
                        help="seconds per mask; if omitted, press Enter to advance")
    parser.add_argument("--loops", type=int, default=1, help="times to repeat the mask sequence (default: 1)")
    parser.add_argument("--defocus-um", type=float, default=0.0, help="defocus added to every mask, um (default 0)")
    parser.add_argument("--combine", action="store_true", help="show the sum of all the masks as one mask")
    args = parser.parse_args()

    paths = sorted(p for pattern in args.masks for p in (glob.glob(pattern) or [pattern]))
    # build all first so a bad file fails before the SLM opens
    design = {"defocus": {"dz_um": args.defocus_um}} if args.defocus_um else {}
    if args.blank:
        masks = [("blank", build_mask(design))]
    elif paths and args.combine:
        masks = [(" + ".join(paths), build_mask(design, paths))]
    elif paths:
        masks = [(p, build_mask(design, [p])) for p in paths]
    else:
        parser.error("give mask file(s) or --blank")
    if args.defocus_um:
        print(f"defocus {args.defocus_um:+g} um added to each mask")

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

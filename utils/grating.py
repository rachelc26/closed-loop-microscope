"""Generate blazed grating .bmp masks (horizontal and vertical) over the full SLM, for a range of periods.

    uv run python -m utils.grating [--periods PX ...] [--directions vertical horizontal] [--out SUBFOLDER]

vertical     vertical lines: the phase ramps along the columns (x), steering horizontally
horizontal   horizontal lines: the phase ramps along the rows (y), steering vertically
--periods    SLM pixels per 2 pi. The phase falls with x or y, as in old scripts/grating_steer.py; a negative period
             reverses the ramp and so the steering direction
--out        subfolder of slm_masks/ to save in (default: grating)

256 levels per 2 pi, as in devices/slm.py. The WFC and LUT are not in the file: they are applied when the mask is
shown. File name: grating_<direction>_period<px>.bmp

Run from the project root, for example:
    uv run python -m utils.grating
    uv run python -m utils.grating --periods 8 -8 12 --directions vertical
"""
import argparse

import numpy as np

from devices.slm import LEVELS, SHAPE, save_bmp
from utils.generate_masks import MASKS_DIR

PERIODS = [2, 4, 8, 16, 32, 64, 128, 256]   # SLM pixels per 2 pi
AXES = {"vertical": 1, "horizontal": 0}     # array axis the phase ramps along


def grating(period, direction, shape=SHAPE):
    """uint8 blazed grating of the given period (SLM pixels, nonzero), covering the whole shape (rows, cols)."""
    axis = AXES[direction]
    ramp = np.round(-np.arange(shape[axis]) * LEVELS / period) % LEVELS
    ramp = ramp.astype(np.uint8)
    return np.broadcast_to(ramp if axis == 1 else ramp[:, None], shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--periods", nargs="+", type=float, default=PERIODS, metavar="PX",
                        help="grating periods, SLM pixels (default: %(default)s)")
    parser.add_argument("--directions", nargs="+", choices=AXES, default=list(AXES), help="default: both")
    parser.add_argument("--out", default="grating", help="output subfolder of slm_masks/ (default: %(default)s)")
    args = parser.parse_args()
    if any(abs(p) < 2 for p in args.periods):
        parser.error("periods must be at least 2 pixels")

    out = MASKS_DIR / args.out
    out.mkdir(parents=True, exist_ok=True)
    for direction in args.directions:
        for period in args.periods:
            path = out / f"grating_{direction}_period{period:g}.bmp"
            save_bmp(grating(period, direction), path)
            print(f"saved {path}")

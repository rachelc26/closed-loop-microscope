"""Axial PSF stack: step the z stage through a range and save one 16-bit grayscale PNG per position.

Run from the project root, for example:
    uv run python -m experiments.z_scan --exposure-s 1/11 --gain-db 6
All options: uv run python -m experiments.z_scan --help
"""
import argparse
import json
import os
from datetime import datetime
from fractions import Fraction

import numpy as np

from devices.camera import Camera
from devices.stage import ZStage, list_stages


def seconds(text):
    """Exposure in seconds, as a decimal (0.0909) or a fraction (1/11)."""
    return float(Fraction(text))


# 1. CONFIGURATION
# Example, run from e:\hardware_stuff (scan options can be left out to use their defaults):
#   uv run python -m experiments.z_scan --exposure-s 1/11 --gain-db 6 --center-mm 4.1 --half-range-mm 0.15 --n-steps 75 --settle-s 1.0
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--exposure-s", type=seconds, required=True, help="camera exposure in seconds, e.g. 1/11 or 0.0909")
parser.add_argument("--gain-db", type=float, required=True, help="camera gain in dB, 0 to 48")
parser.add_argument("--center-mm", type=float, default=4.1, help="scan centre (default 4.1)")
parser.add_argument("--half-range-mm", type=float, default=0.15, help="scan half range (default 0.15)")
parser.add_argument("--n-steps", type=int, default=75, help="number of slices (default 75)")
parser.add_argument("--settle-s", type=float, default=1.0, help="vibration wait after each move (default 1.0)")
args = parser.parse_args()

Z_SERIAL = "27266403"
SAVE_DIR_BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "psfs", "stack")

# Generate scan positions
axial_scan = np.linspace(args.center_mm - args.half_range_mm, args.center_mm + args.half_range_mm, args.n_steps)

# 2. INITIALIZE HARDWARE
for sn, description in list_stages():
    print(f"found SN: {sn}; description {description}")

# `with` closes both devices on exit, and stops the stage on an error or Ctrl+C
with ZStage(Z_SERIAL) as stage, Camera(exposure_us=args.exposure_s * 1e6, gain_db=args.gain_db) as cam:
    settings = cam.settings()
    print(f" connected to: {settings['model']} ({settings['exposure_us']:.0f} us, {settings['gain_db']:.2f} dB)")
    print(f" stage at {stage.position:.4f} mm")

    run_idx = 1
    while os.path.exists(f"{SAVE_DIR_BASE}_{run_idx}"):
        run_idx += 1
    SAVE_DIR = f"{SAVE_DIR_BASE}_{run_idx}"
    os.makedirs(SAVE_DIR)
    print(f"Saving to {SAVE_DIR}")

    # settings as read back from the devices, plus each frame's actual position
    metadata = {"started": datetime.now().isoformat(timespec="seconds"), "args": vars(args),
                "camera": settings, "stage": stage.settings(), "frames": []}

    # 3. EXECUTION LOOP
    try:
        for ii, target_pos in enumerate(axial_scan):
            print(f" slice {ii + 1} / {len(axial_scan)}: moving to {target_pos:.4f}...")
            z = stage.move_to(target_pos, settle_s=args.settle_s)
            filename = os.path.join(SAVE_DIR, f"img_z{round(target_pos * 1e3)}.png")
            img = cam.snap_png(filename)  # 16-bit grayscale PNG
            metadata["frames"].append({"file": os.path.basename(filename), "target_mm": float(target_pos),
                                       "position_mm": z, "max": int(img.max())})
            print(f" captured {filename}  (max {int(img.max())})")
    finally:
        metadata["ended"] = datetime.now().isoformat(timespec="seconds")
        with open(os.path.join(SAVE_DIR, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

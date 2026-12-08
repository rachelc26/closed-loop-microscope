"""Dark-frame sweep over exposure at one gain (camera capped), saved for reference: dark level, dark noise and
dark current against exposure, beyond the short range a PTC run's own dark pairs cover. Capture only, no analysis.

Saves to U:\\eng_research_cisl\\syc\\autonomous_microscopy\\PTC\\darks_<gain>dB_<n>\\ :
    dark_sweep.npy   uint16, shape (n_exposures, n_frames, H, W)
    metadata.json    exposures as the camera set them, start / end time, camera settings
Pauses once for you to cap the camera and approve the plan.

Run from the project root, for example:
    uv run python -m experiments.ptc_darks --gain-db 25 --max-exposure-s 1
All options: uv run python -m experiments.ptc_darks --help
"""
import argparse
import json
import os
from datetime import datetime
from fractions import Fraction

import imagingcontrol4 as ic4
import numpy as np

from analysis.ptc import crop_roi
from devices.camera import Camera


def seconds(text):
    """Exposure in seconds, as a decimal (0.0909) or a fraction (1/11)."""
    return float(Fraction(text))


# 1. CONFIGURATION
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--gain-db", type=float, required=True, help="camera gain in dB")
parser.add_argument("--max-exposure-s", type=seconds, required=True, help="longest exposure, e.g. 1 or 2x the working one")
parser.add_argument("--n-exposures", type=int, default=10,
                    help="exposures, evenly spaced from the camera minimum to --max-exposure-s (default 10)")
parser.add_argument("--n-frames", type=int, default=2, help="frames kept per exposure, at least 2 (default 2)")
parser.add_argument("--roi", type=int, default=256, help="central ROI size for the printed dark level (default 256)")
parser.add_argument("--save-size", type=int, default=1024, help="central crop saved per frame, 0 = full frame (default 1024)")
args = parser.parse_args()
if args.n_frames < 2:
    parser.error("--n-frames must be at least 2")

DATA_ROOT = r"U:\eng_research_cisl\syc\autonomous_microscopy\PTC"   # same folder as the PTC runs
SAVE_DIR_BASE = os.path.join(DATA_ROOT, f"darks_{args.gain_db:g}dB")

# On-camera processing that changes pixel statistics, switched off as in experiments.ptc
RAW_SETTINGS = {ic4.PropId.GAMMA: 1.0, ic4.PropId.SHARPNESS: 0.0, ic4.PropId.DENOISE: 0.0,
                ic4.PropId.TONE_MAPPING_ENABLE: False, ic4.PropId.LUT_ENABLE: False}


def read_back(cam, name):
    try:
        return cam.props.get_value_str(name)
    except ic4.IC4Exception:
        return None   # this camera has no such property


def roi_mean(img):
    return float(crop_roi(img, args.roi).mean())


def snap_frames(cam, exposure_s, tol=0.01, max_frames=12):
    """Set the exposure and return --n-frames consecutive frames taken with it, cropped to --save-size.
    Settles as experiments.ptc.snap_pair does: discard 2, then snap until two frames in a row agree within tol."""
    cam.exposure_us = exposure_s * 1e6
    cam.snap(discard=1)                      # 2 frames thrown away
    prev = cam.snap()
    for _ in range(max_frames):
        cur = cam.snap()
        if abs(roi_mean(cur) - roi_mean(prev)) <= tol * roi_mean(prev):
            break
        prev = cur
    else:
        print(f"  WARNING: dark level did not settle at {exposure_s * 1e3:.1f} ms (light leak flicker?)")
    frames = [prev, cur] + [cam.snap() for _ in range(args.n_frames - 2)]
    return np.stack([crop_roi(f, args.save_size or None) for f in frames])


# 2. INITIALIZE CAMERA AND LOCK PROCESSING
# Open at a short exposure: the sweep only goes from short to long, so snap()'s timeout (set from the
# current exposure) never has to wait out a longer frame left in the pipeline from a previous run.
with Camera(exposure_us=1000, gain_db=args.gain_db) as cam:
    for name, value in RAW_SETTINGS.items():
        cam.props.try_set_value(name, value)
    processing = {name: read_back(cam, name) for name in [*RAW_SETTINGS, ic4.PropId.BLACK_LEVEL]}
    print(f" connected: {cam.settings()['model']} at {cam.gain_db:.2f} dB")
    print(f" processing now: {processing}  (None = not on this camera; BlackLevel is recorded, not changed)")

    # 3. PLAN
    t_min = cam.props.find_float(ic4.PropId.EXPOSURE_TIME).minimum / 1e6
    exposures = np.linspace(t_min, args.max_exposure_s, args.n_exposures)
    side = args.save_size or max(cam.settings()["width"], cam.settings()["height"])
    n_saved = args.n_exposures * args.n_frames
    est_s = (args.n_frames + 2) * exposures.sum()   # +2: discarded / settling frames
    print(f"\n{args.n_exposures} exposures ({exposures[0] * 1e3:.3f} to {exposures[-1] * 1e3:.1f} ms) x "
          f"{args.n_frames} frames = {n_saved} frames, about {n_saved * side * side * 2 / 1e6:.0f} MB, "
          f"at least {est_s:.0f} s of exposure")
    input("Pause 1: cap ON / lights OFF, then press Enter to capture (Ctrl+C to stop) ")

    run_idx = 1
    while os.path.exists(f"{SAVE_DIR_BASE}_{run_idx}"):
        run_idx += 1
    SAVE_DIR = f"{SAVE_DIR_BASE}_{run_idx}"
    os.makedirs(SAVE_DIR)
    print(f"Saving to {SAVE_DIR}")
    metadata = {"started": datetime.now().isoformat(timespec="seconds"), "args": vars(args),
                "camera": cam.settings(), "processing": processing, "exposures_s": [], "files": []}

    # 4. SWEEP, shortest exposure first
    try:
        stack = []
        for i, t in enumerate(exposures):
            stack.append(snap_frames(cam, t))
            metadata["exposures_s"].append(cam.exposure_us / 1e6)   # as the camera actually set it
            print(f"  {i + 1}/{len(exposures)}: {t * 1e3:9.3f} ms, dark level {crop_roi(stack[-1], args.roi).mean():.1f}")
        np.save(os.path.join(SAVE_DIR, "dark_sweep.npy"), np.stack(stack))
        metadata["files"] = sorted(os.listdir(SAVE_DIR))
        print(f"  saved {n_saved} frames to dark_sweep.npy")
    finally:
        metadata["ended"] = datetime.now().isoformat(timespec="seconds")
        with open(os.path.join(SAVE_DIR, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

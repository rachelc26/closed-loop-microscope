"""Photon transfer curve (PTC) calibration at one gain: sweep exposure under steady light, then take dark frames.

Saves raw .npy frames to U:\\eng_research_cisl\\syc\\autonomous_microscopy\\PTC\\ptc_<gain>dB_<n>\\ and fits them with analysis.ptc.analyze_run.
Pauses for you to switch the light on, to approve the exposure list, and to cap the camera.

Run from the project root, for example:
    uv run python -m experiments.ptc --gain-db 6 --exposure-s 1/11
All options: uv run python -m experiments.ptc --help
"""
import argparse
import json
import os
from datetime import datetime
from fractions import Fraction

import imagingcontrol4 as ic4
import numpy as np

from analysis.ptc import CLIP_ADU, analyze_run, crop_roi
from devices.camera import Camera


def seconds(text):
    """Exposure in seconds, as a decimal (0.0909) or a fraction (1/11)."""
    return float(Fraction(text))


# 1. CONFIGURATION
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--gain-db", type=float, required=True, help="camera gain in dB to calibrate")
parser.add_argument("--exposure-s", type=seconds, required=True, help="working exposure, for the dark stack")
parser.add_argument("--n-steps", type=int, default=25, help="exposure steps in the sweep (default 25)")
parser.add_argument("--n-dark", type=int, default=64, help="frames in the dark stack (default 64)")
parser.add_argument("--roi", type=int, default=256, help="central ROI size used for statistics (default 256)")
parser.add_argument("--save-size", type=int, default=1024, help="central crop saved per frame, 0 = full frame (default 1024)")
parser.add_argument("--max-exposure-s", type=seconds, default=2.0, help="give up finding saturation past this (default 2)")
args = parser.parse_args()

DATA_ROOT = r"U:\eng_research_cisl\syc\autonomous_microscopy\PTC"   # research share, not the home drive (quota)
SAVE_DIR_BASE = os.path.join(DATA_ROOT, f"ptc_{args.gain_db:g}dB")

# On-camera processing that changes pixel statistics, and the value that switches each off.
# camera.py already sets Mono16 and turns auto exposure / auto gain off; these are otherwise left as found.
RAW_SETTINGS = {ic4.PropId.GAMMA: 1.0, ic4.PropId.SHARPNESS: 0.0, ic4.PropId.DENOISE: 0.0,
                ic4.PropId.TONE_MAPPING_ENABLE: False, ic4.PropId.LUT_ENABLE: False}


def read_back(cam, name):
    try:
        return cam.props.get_value_str(name)
    except ic4.IC4Exception:
        return None   # this camera has no such property


def roi_mean(img):
    return float(crop_roi(img, args.roi).mean())


def snap_pair(cam, exposure_s, tol=0.01, max_frames=12):
    """Set the exposure and return two consecutive frames (A, B) taken with it, cropped to --save-size.

    Frames already in the camera's pipeline when the exposure changes keep the old exposure, and one
    discarded frame was not always enough (ptc_30dB_1). So discard 2, then snap until two frames in a
    row have the same ROI mean within tol, and return those two."""
    cam.exposure_us = exposure_s * 1e6
    cam.snap(discard=1)                      # 2 frames thrown away
    prev = cam.snap()
    for _ in range(max_frames):
        cur = cam.snap()
        if abs(roi_mean(cur) - roi_mean(prev)) <= tol * roi_mean(prev):
            break
        prev = cur
    else:
        print(f"  WARNING: frames did not settle at {exposure_s * 1e3:.3f} ms (light flicker?); keeping the last two")
    return crop_roi(prev, args.save_size or None), crop_roi(cur, args.save_size or None)


def probe(cam, exposure_s):
    """ROI mean and fraction of clipped ROI pixels at this exposure."""
    roi = crop_roi(snap_pair(cam, exposure_s)[1], args.roi)
    return float(roi.mean()), float(np.mean(roi >= CLIP_ADU))


# 2. INITIALIZE CAMERA AND LOCK PROCESSING
with Camera(exposure_us=args.exposure_s * 1e6, gain_db=args.gain_db) as cam:
    for name, value in RAW_SETTINGS.items():
        cam.props.try_set_value(name, value)   # skips quietly if the camera lacks it; read back below
    processing = {name: read_back(cam, name) for name in [*RAW_SETTINGS, ic4.PropId.BLACK_LEVEL]}
    print(f" connected: {cam.settings()['model']} at {cam.gain_db:.2f} dB")
    print(f" processing now: {processing}  (None = not on this camera; BlackLevel is recorded, not changed)")

    # 3. STAGE A: FIND THE EXPOSURE RANGE (light on)
    input("\nPause 1: light ON, cap OFF, then press Enter ")
    t_min = cam.props.find_float(ic4.PropId.EXPOSURE_TIME).minimum / 1e6
    range_log = []

    def log_probe(t):
        mean, clipped = probe(cam, t)
        range_log.append({"exposure_s": t, "roi_mean": mean, "clipped_frac": clipped})
        print(f"  {t * 1e3:10.3f} ms | ROI mean {mean:8.1f} | clipped {100 * clipped:6.2f}%")
        return mean, clipped

    # A1. start at the shortest exposure: must not already be saturated
    print("Stage A: doubling the exposure until the ROI saturates")
    mean, clipped = log_probe(t_min)
    if clipped > 0.01:
        raise SystemExit("ROI is clipped at the shortest exposure: dim the light and run again.")
    # A2-A3. double until >1% of ROI pixels clip, or the mean stops rising (full well before the ADC clips)
    t_lo, prev = t_min, mean
    while True:
        t_hi = 2 * t_lo
        if t_hi > args.max_exposure_s:
            raise SystemExit(f"No saturation by {args.max_exposure_s} s: brighten the light or raise --max-exposure-s.")
        mean, clipped = log_probe(t_hi)
        if clipped > 0.01 or (mean > 0.25 * CLIP_ADU and mean < 1.1 * prev):
            break
        t_lo, prev = t_hi, mean
    # A4. halve the gap between the last unsaturated and first saturated exposure 4 times (to within ~6%)
    print("Stage A: narrowing down the saturation exposure")
    mean_hi = mean
    for _ in range(4):
        t_mid = (t_lo + t_hi) / 2
        mean, clipped = log_probe(t_mid)
        if clipped > 0.01 or mean >= 0.97 * mean_hi:
            t_hi, mean_hi = t_mid, mean
        else:
            t_lo = t_mid
    t_sat = t_hi
    # A5. evenly spaced exposures up to 1.2 x saturation, so a few points show the roll-off
    exposures = np.linspace(t_min, 1.2 * t_sat, args.n_steps)

    # 4. RECAP BEFORE CAPTURING
    n_bright, n_dark_pairs = 2 * args.n_steps, 2 * args.n_steps
    print(f"\nSaturation at about {t_sat * 1e3:.3f} ms. Sweep: {args.n_steps} exposures, "
          f"{exposures[0] * 1e3:.3f} to {exposures[-1] * 1e3:.3f} ms")
    print(f"  B. bright pairs     (light on) : {n_bright} frames")
    print(f"  C. dark stack       (cap on)   : {args.n_dark} frames at {args.exposure_s * 1e3:.3f} ms")
    print(f"  D. dark pairs       (cap on)   : {n_dark_pairs} frames")
    print(f"  total saved: {n_bright + args.n_dark + n_dark_pairs} frames, plus at least 2 discarded per exposure change")
    input("Pause 2: press Enter to capture (Ctrl+C to stop) ")

    run_idx = 1
    while os.path.exists(f"{SAVE_DIR_BASE}_{run_idx}"):
        run_idx += 1
    SAVE_DIR = f"{SAVE_DIR_BASE}_{run_idx}"
    os.makedirs(SAVE_DIR)
    print(f"Saving to {SAVE_DIR}")
    metadata = {"started": datetime.now().isoformat(timespec="seconds"), "args": vars(args),
                "camera": cam.settings(), "processing": processing, "range_finding": range_log,
                "exposures_s": [], "files": []}

    try:
        # 5. STAGE B: BRIGHT PAIRS, two consecutive frames per exposure
        for i, t in enumerate(exposures):
            pair = np.stack(snap_pair(cam, t))
            np.save(os.path.join(SAVE_DIR, f"step_{i:02d}_bright.npy"), pair)
            metadata["exposures_s"].append(cam.exposure_us / 1e6)   # as the camera actually set it
            print(f"  B {i + 1}/{args.n_steps}: {t * 1e3:.3f} ms, ROI mean {crop_roi(pair[0], args.roi).mean():.1f}")

        # 6. STAGES C AND D: DARK FRAMES (cap on)
        input("\nPause 3: cap ON / lights OFF, then press Enter ")
        dark = [*snap_pair(cam, args.exposure_s)]   # first two, after the exposure has settled
        dark += [crop_roi(cam.snap(), args.save_size or None) for _ in range(args.n_dark - 2)]
        np.save(os.path.join(SAVE_DIR, "dark_stack.npy"), np.stack(dark))
        print(f"  C: {args.n_dark} dark frames saved")
        dark_means = []
        for i, t in enumerate(exposures):
            pair = np.stack(snap_pair(cam, t))
            np.save(os.path.join(SAVE_DIR, f"step_{i:02d}_dark.npy"), pair)
            dark_means.append(float(crop_roi(pair, args.roi).mean()))
        print(f"  D: {n_dark_pairs} dark frames saved")
        # light leak: the dark level should hardly rise with exposure
        if dark_means[-1] - dark_means[0] > 0.01 * (CLIP_ADU - dark_means[0]):
            print(f"  WARNING: dark level rises from {dark_means[0]:.1f} to {dark_means[-1]:.1f} with exposure: light leak?")
        metadata["files"] = sorted(os.listdir(SAVE_DIR))
    finally:
        metadata["ended"] = datetime.now().isoformat(timespec="seconds")
        with open(os.path.join(SAVE_DIR, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

# 7. ANALYSIS (camera closed); rerun later with: uv run python -m analysis.ptc <folder>
analyze_run(SAVE_DIR, roi_size=args.roi)

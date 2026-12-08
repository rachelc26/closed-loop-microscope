"""Photon transfer curve (PTC) analysis.

    uv run python -m analysis.ptc U:\\eng_research_cisl\\syc\\autonomous_microscopy\\PTC\\ptc_6dB_1   # refit a saved run
    uv run python -m analysis.ptc                                  # self-test on synthetic frames
"""
import json
import sys

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Tuple, Optional

CLIP_ADU = 65500   # Mono16 values at or above this count as clipped (12-bit data shifted up tops out at 65520)


def crop_roi(img: np.ndarray, roi_size: Optional[int] = 256) -> np.ndarray:
    """Extract a central square ROI of size roi_size x roi_size."""
    if roi_size is None:
        return img
    h, w = img.shape[-2], img.shape[-1]
    cy, cx = h // 2, w // 2
    half = roi_size // 2
    return img[..., cy - half : cy + half, cx - half : cx + half]


def compute_dark_stats(
    dark_stack: np.ndarray, roi_size: Optional[int] = 256
) -> Tuple[float, float]:
    """
    Compute mean dark offset (ADU) and temporal read noise (ADU rms)
    from a stack of N dark frames with shape (N, H, W).
    """
    roi = crop_roi(dark_stack, roi_size)
    dark_mean = float(np.mean(roi))
    # Temporal variance per pixel across the stack, then averaged over the ROI
    read_var = float(np.mean(np.var(roi, axis=0, ddof=1)))
    return dark_mean, np.sqrt(read_var)


def compute_ptc_point(
    I_A: np.ndarray,
    I_B: np.ndarray,
    dark_mean: float,
    roi_size: Optional[int] = 256,
) -> Tuple[float, float, float]:
    """
    Compute one PTC data point from a consecutive frame pair (I_A, I_B).

    Returns:
        signal_mean: Dark-subtracted mean signal (ADU)
        temporal_var: Temporal variance = 0.5 * Var(I_A - I_B) (ADU^2)
        drift_adu: Mean frame-to-frame difference = mean(I_A - I_B) (ADU)
    """
    A = crop_roi(I_A, roi_size)
    B = crop_roi(I_B, roi_size)

    diff = A - B
    signal_mean = 0.5 * float(np.mean(A + B)) - dark_mean
    temporal_var = 0.5 * float(np.var(diff, ddof=1))
    drift_adu = float(np.mean(diff))
    return signal_mean, temporal_var, drift_adu


def fit_ptc(
    means: np.ndarray,
    variances: np.ndarray,
    fit_range_frac: Tuple[float, float] = (0.05, 0.70),
    valid: Optional[np.ndarray] = None,
) -> dict:
    """
    Fit the linear shot-noise region: Var = K * (mean - dark) + read_var.
    valid: optional boolean mask of points allowed in the fit (e.g. False where the ROI has clipped pixels).
    """
    # Identify saturation peak (maximum variance before roll-off)
    peak_idx = int(np.argmax(variances))
    sat_signal = float(means[peak_idx])

    low_bound = fit_range_frac[0] * sat_signal
    high_bound = fit_range_frac[1] * sat_signal
    mask = (means >= low_bound) & (means <= high_bound) & (means > 0)
    if valid is not None:
        mask &= valid

    if np.sum(mask) < 3:
        raise ValueError("Not enough points in the linear fit range. Adjust fit_range_frac.")

    slope_K, intercept_read_var = np.polyfit(means[mask], variances[mask], deg=1)
    read_noise_adu = float(np.sqrt(max(intercept_read_var, 0.0)))
    read_noise_e = read_noise_adu / slope_K if slope_K > 0 else np.nan
    fwc_e = sat_signal / slope_K if slope_K > 0 else np.nan

    return {
        "gain_K_adu_per_e": float(slope_K),
        "read_noise_adu": read_noise_adu,
        "intercept_adu2": float(intercept_read_var),   # signed; read_noise_adu clamps it at 0
        "read_noise_e": float(read_noise_e),
        "sat_signal_adu": sat_signal,
        "fwc_e": float(fwc_e),
        "fit_mask": mask,
    }


def plot_ptc(
    means: np.ndarray,
    variances: np.ndarray,
    fit_res: dict,
    save_path: Optional[str] = None,
    show: bool = True,
    read_noise: Optional[Tuple[float, float]] = None,
) -> None:
    """Plot linear (EMVA 1288) and log-log Photon Transfer Curves.
    read_noise: (ADU, e-) measured from darks, for the log-log model and title; default is the fit intercept."""
    K = fit_res["gain_K_adu_per_e"]
    fit_rn_adu = fit_res["read_noise_adu"]
    rn_adu, rn_e = read_noise if read_noise is not None else (fit_rn_adu, fit_res["read_noise_e"])
    mask = fit_res["fit_mask"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # 1. Linear PTC: Variance vs Mean Signal
    ax = axes[0]
    ax.scatter(means, variances, label="Measured pairs", alpha=0.75)
    ax.scatter(means[mask], variances[mask], color="tab:orange", label="Linear fit region")
    x_line = np.linspace(0, fit_res["sat_signal_adu"], 200)
    ax.plot(x_line, K * x_line + fit_rn_adu**2, "k--", label=f"Fit: K={K:.4f} ADU/e-")
    ax.set_xlabel("Mean Signal - Dark Offset (ADU)")
    ax.set_ylabel("Temporal Variance (ADU²)")
    ax.set_title("Linear PTC (EMVA 1288)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Classic Log-Log PTC: Noise Std vs Mean Signal
    ax = axes[1]
    pos = (means > 0) & (variances > 0)
    ax.loglog(means[pos], np.sqrt(variances[pos]), "o", label="Measured σ")
    ax.loglog(
        x_line[1:],
        np.sqrt(K * x_line[1:] + rn_adu**2),
        "k--",
        label="Model (slope 0.5 in shot regime)",
    )
    ax.set_xlabel("Mean Signal - Dark Offset (ADU)")
    ax.set_ylabel("Temporal Noise σ (ADU)")
    ax.set_title(f"Log-Log PTC | Read Noise: {rn_adu:.2f} ADU ({rn_e:.2f} e-)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show() if show else plt.close(fig)


def plot_checks(rows: List[Tuple[str, np.ndarray, np.ndarray]], roi_size: int, save_path: str) -> None:
    """Sanity-check figure, one row per (label, frame A, frame B): frame with the ROI marked,
    A - B inside the ROI, and a histogram of the ROI values (log counts, clip level marked).
    Frames and histograms all use the full 0-65535 range. A spike at the clip line = clipping;
    a long right tail in the dark row = hot pixels."""
    fig, axes = plt.subplots(len(rows), 3, figsize=(14, 4 * len(rows)), squeeze=False)
    for (label, A, B), (ax_img, ax_diff, ax_hist) in zip(rows, axes):
        h, w = A.shape
        roi = crop_roi(A, roi_size)
        ax_img.imshow(A, cmap="gray", vmin=0, vmax=65535)   # fixed scale, so brightness compares across rows
        ax_img.add_patch(plt.Rectangle(((w - roi_size) / 2, (h - roi_size) / 2), roi_size, roi_size,
                                       fill=False, color="tab:orange"))
        ax_img.set_title(f"{label}: frame A (ROI in orange)")
        im = ax_diff.imshow(roi - crop_roi(B, roi_size), cmap="RdBu")
        fig.colorbar(im, ax=ax_diff)
        ax_diff.set_title("A - B in ROI (should look like plain noise)")
        # same full Mono16 axis on every row so rows compare; 256-wide bins are a multiple of any bit shift
        ax_hist.hist(roi.ravel(), bins=np.arange(0, 65536 + 256, 256), log=True)
        ax_hist.set_xlim(0, 65536)
        ax_hist.axvline(CLIP_ADU, color="r", ls="--", label="clip level")
        ax_hist.legend()
        ax_hist.set_title(f"ROI mean {roi.mean():.1f}, std {roi.std():.1f}, "
                          f"clipped {100 * np.mean(roi >= CLIP_ADU):.2f}%")
        ax_hist.set_xlabel("Pixel value (Mono16)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)


def dark_at(result: dict, exposure_s: float) -> Tuple[float, float]:
    """(dark offset, read noise rms) in Mono16 ADU at this exposure, from a ptc_result.json dict.
    Use in place of dark_offset_adu / read_noise_adu when the experiment exposure differs from the dark stack's."""
    dve = result["dark_vs_exposure"]
    lo, hi = dve["valid_exposure_s"]
    if not lo <= exposure_s <= hi:
        print(f"warning: {exposure_s} s is outside the calibrated range {lo:.6f}-{hi:.6f} s (extrapolating)")
    offset = dve["offset_adu"][0] + dve["offset_adu"][1] * exposure_s
    var = dve["noise_var_adu2"][0] + dve["noise_var_adu2"][1] * exposure_s
    return offset, float(np.sqrt(max(var, 0.0)))


def analyze_run(run_dir, roi_size: int = 256) -> dict:
    """Fit a run saved by experiments.ptc. Writes ptc.png, checks.png and ptc_result.json into run_dir."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "metadata.json").read_text())
    n_steps = len(meta["exposures_s"])
    dark_stack = np.load(run_dir / "dark_stack.npy").astype(np.float64)
    dark_mean, dark_rn = compute_dark_stats(dark_stack, roi_size)

    means, variances, drifts, clipped = [], [], [], []
    dark_means, dark_vars, dark_ok = [], [], []
    for i in range(n_steps):
        A, B = np.load(run_dir / f"step_{i:02d}_bright.npy").astype(np.float64)
        # dark offset and temporal variance at this step's own exposure (both creep with exposure time)
        dA, dB = np.load(run_dir / f"step_{i:02d}_dark.npy").astype(np.float64)
        dark_i, dark_var_i, _ = compute_ptc_point(dA, dB, 0.0, roi_size)
        dark_means.append(dark_i)
        dark_vars.append(dark_var_i)
        dark_ok.append(not np.any(crop_roi(dA, roi_size) >= CLIP_ADU))
        m, v, d = compute_ptc_point(A, B, dark_i, roi_size)
        means.append(m)
        variances.append(v)
        drifts.append(abs(d) / max(m, 1.0))
        clipped.append(np.mean(crop_roi(A, roi_size) >= CLIP_ADU))
    means, variances, clipped = np.array(means), np.array(variances), np.array(clipped)

    fit = fit_ptc(means, variances, valid=clipped == 0)
    K, mask = fit["gain_K_adu_per_e"], fit["fit_mask"]
    # Read noise from the dark pair at the shortest exposure (step 0): no dark current or leak to speak of.
    # Not the fit intercept (an extrapolation to zero signal, too noisy) and not the dark stack (taken at
    # --exposure-s, so it includes dark-current / leak noise when that is long).
    if not dark_ok[0]:
        raise ValueError("Dark pair at the shortest exposure has clipped pixels: cannot measure read noise.")
    rn = float(np.sqrt(dark_vars[0]))
    rn_e = rn / K
    # Fit intercept vs measured read variance, reported only: a few % curvature in the PTC (conversion gain
    # changing with signal) moves the extrapolated intercept a lot, so a mismatch here is expected.
    fit_rn = fit["read_noise_adu"]
    intercept_e2, read_var_e2 = fit["intercept_adu2"] / K ** 2, rn_e ** 2

    # log-log slope of the shot noise alone over the fit range; 0.5 for a linear camera
    shot = variances[mask] - rn ** 2
    ok = shot > 0
    slope = float(np.polyfit(np.log(means[mask][ok]), 0.5 * np.log(shot[ok]), 1)[0])

    # Dark level vs exposure from the stage D pairs: offset = a + b*t and noise variance = c + d*t
    # (b, d come from dark current). Lets you use any exposure inside the sweep without new dark frames.
    t, ok_d = np.array(meta["exposures_s"]), np.array(dark_ok)
    b_off, a_off = np.polyfit(t[ok_d], np.array(dark_means)[ok_d], 1)
    d_var, c_var = np.polyfit(t[ok_d], np.array(dark_vars)[ok_d], 1)
    dark_vs_exposure = {"offset_adu": [float(a_off), float(b_off)], "noise_var_adu2": [float(c_var), float(d_var)],
                        "valid_exposure_s": [float(t[ok_d].min()), float(t[ok_d].max())],
                        "form": "value = first + second * exposure_s (Mono16 units)"}

    # Mono16 from a lower-bit ADC is shifted up: every value is then a multiple of 2**shift
    shift = int(np.gcd.reduce(np.unique(dark_stack[:2]).astype(np.int64)))

    checks = {
        "log-log slope 0.45-0.55": bool(0.45 <= slope <= 0.55),
        "light drift between A and B < 0.5% (fit points)": bool(np.max(np.array(drifts)[mask]) < 0.005),
        "at least 5 points in fit": bool(mask.sum() >= 5),
    }
    sim = {"gain_K": K, "read_noise_adu": rn, "dark_offset_adu": dark_mean,
           "max_adu": dark_mean + fit["sat_signal_adu"]}   # the arguments of apply_camera_noise
    result = {
        "gain_db": meta["camera"]["gain_db"],
        "mono16": sim,
        "native": {k: v / shift for k, v in sim.items()} | {"bit_shift_factor": shift},
        "read_noise_e": rn_e,
        "read_noise_exposure_s": float(meta["exposures_s"][0]),
        "fit_intercept_read_noise_adu": fit_rn,
        "fit_intercept_e2": intercept_e2,
        "read_var_e2": read_var_e2,
        "fwc_e": fit["fwc_e"],
        "dark_stack_read_noise_adu": dark_rn,
        "dark_stack_exposure_s": meta["args"]["exposure_s"],
        "dark_vs_exposure": dark_vs_exposure,
        "loglog_slope": slope,
        "checks": checks,
    }
    (run_dir / "ptc_result.json").write_text(json.dumps(result, indent=2))

    plot_ptc(means, variances, fit, save_path=str(run_dir / "ptc.png"), show=False, read_noise=(rn, rn_e))
    def pair(i):
        return tuple(np.load(run_dir / f"step_{i:02d}_bright.npy").astype(np.float64))
    top_fit = int(np.flatnonzero(mask)[-1])
    plot_checks([("lowest light", *pair(0)),
                 (f"brightest in fit (step {top_fit})", *pair(top_fit)),
                 ("highest light (past saturation)", *pair(n_steps - 1)),
                 ("dark", dark_stack[0], dark_stack[1])], roi_size, str(run_dir / "checks.png"))

    print(f"K = {K:.4f} ADU/e-, read noise = {rn:.2f} ADU ({rn_e:.2f} e-) at the shortest exposure, "
          f"dark stack noise = {dark_rn:.2f} ADU ({dark_rn / K:.2f} e-) at {meta['args']['exposure_s'] * 1e3:.3f} ms, "
          f"dark = {dark_mean:.1f} ADU, saturation = {fit['sat_signal_adu']:.0f} ADU above dark "
          f"(FWC ~ {fit['fwc_e']:.0f} e-), values are multiples of {shift}")
    print(f"Dark vs exposure: offset = {a_off:.1f} + {b_off:.1f}*t ADU, noise var = {c_var:.0f} + {d_var:.0f}*t ADU^2 "
          f"(t in s, valid {t[ok_d].min():.6f}-{t[ok_d].max():.6f} s)")
    print(f"  INFO  fit intercept {intercept_e2:.2f} e-^2 vs read variance from darks {read_var_e2:.2f} e-^2 "
          f"(not checked: PTC curvature makes the intercept unreliable)")
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'WARN'}  {name}")
    print(f"Saved ptc_result.json, ptc.png, checks.png in {run_dir}")
    return result


def run_synthetic_demo() -> None:
    """Quick self-test using synthetic Poisson-Gaussian camera frames."""
    rng = np.random.default_rng(42)
    true_K = 0.45           # ADU / e-
    true_rn_adu = 2.1       # ADU rms
    true_dark = 100.0       # ADU
    max_adu = 4095.0        # 12-bit

    # Simulate 50 dark frames
    dark_stack = np.clip(
        np.round(true_dark + rng.normal(0, true_rn_adu, size=(50, 256, 256))),
        0,
        max_adu,
    )
    dark_mean, dark_rn = compute_dark_stats(dark_stack, roi_size=256)

    # Simulate 25 exposure steps from dim to saturation
    expected_e_levels = np.geomspace(5.0, 12000.0, 25)
    means, variances = [], []

    for mu_e in expected_e_levels:
        pair = []
        for _ in range(2):
            e_frame = rng.poisson(mu_e, size=(256, 256))
            adu = e_frame * true_K + true_dark + rng.normal(0, true_rn_adu, size=(256, 256))
            pair.append(np.clip(np.round(adu), 0, max_adu))
        m, v, drift = compute_ptc_point(pair[0], pair[1], dark_mean, roi_size=256)
        means.append(m)
        variances.append(v)

    means = np.array(means)
    variances = np.array(variances)
    fit_res = fit_ptc(means, variances)

    print(f"Dark stack  -> offset: {dark_mean:.2f} ADU, read noise: {dark_rn:.2f} ADU")
    print(f"PTC fit     -> K: {fit_res['gain_K_adu_per_e']:.4f} ADU/e- (true: {true_K})")
    print(f"               read noise: {fit_res['read_noise_adu']:.2f} ADU ({fit_res['read_noise_e']:.2f} e-)")
    print(f"               saturation: {fit_res['sat_signal_adu']:.1f} ADU (FWC ~ {fit_res['fwc_e']:.0f} e-)")
    plot_ptc(means, variances, fit_res)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        analyze_run(sys.argv[1])
    else:
        run_synthetic_demo()
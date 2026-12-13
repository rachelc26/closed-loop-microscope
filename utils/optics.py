"""Pupil grid and phase components. Every phase is in radians and NOT wrapped, so components can be summed.

    grid = pupil_grid(shape, size)          # coordinates; devices.slm.slm_grid() gives the SLM's own grid
    phase = edof(grid, weights) + tilt(grid, 25) + defocus(grid, -75)

To add a component (e.g. an aberration): write a function f(grid, **params) that returns radians, and list it in
PHASES. It can then be used by name in any design (devices.slm.build_phase, utils.generate_masks).
System parameters come from config.toml [optics]. From dual_fov/utils/grids.py and dual_fov/optics/base_pupil.py.
"""
import math
import tomllib
from pathlib import Path
from typing import NamedTuple

import torch

with open(Path(__file__).resolve().parent.parent / "config.toml", "rb") as f:
    OPTICS = tomllib.load(f)["optics"]

LENSLETS_3X3 = [[2 / 3 * x, 2 / 3 * y] for y in (-1, 0, 1) for x in (-1, 0, 1)]


# ── Grid ──
class Grid(NamedTuple):
    """Pupil coordinates normalized to the NA (r = 1 at the cutoff)."""
    xx: torch.Tensor         # along rows
    yy: torch.Tensor         # along columns (the split/tilt axis)
    r: torch.Tensor
    theta: torch.Tensor
    aperture: torch.Tensor   # bool, True inside the NA


def pupil_grid(shape, size):
    """Grid of shape (rows, cols), centred on pixel (rows // 2, cols // 2).
    size: pixels across the full (square) pupil-plane field, which sets the pixel pitch."""
    o = OPTICS
    step = o["wavelength_m"] * o["mag"] / (size * o["pix_size_m"] * o["NA"])
    x, y = ((torch.arange(n, dtype=torch.float64) - n // 2) * step for n in shape)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    r = torch.hypot(xx, yy)
    return Grid(xx, yy, r, torch.atan2(-yy, xx), r <= 1)


# ── Phase components (rad, unwrapped) ──
def asphere(r, weights):
    """2 pi * sum_i w_i r^(i+1), weights in waves."""
    return 2 * torch.pi * sum(w * r ** (i + 1) for i, w in enumerate(weights))


def edof(grid, weights):
    """Centred asphere EDOF."""
    return asphere(grid.r, weights)


def vpsf(grid, weights, d=0.5):
    """Split-aperture EDOF: each half (split on yy) is an asphere centred at yy = +/- d. No tilt: add tilt()."""
    centre = torch.where(grid.yy < 0, -d, d)
    return asphere(torch.hypot(grid.xx, grid.yy - centre), weights)


def tilt(grid, t):
    """Opposite tilts of t waves on the two halves of the pupil, split on yy."""
    return -2 * torch.pi * t * grid.yy.abs()


def lightfield(grid, t, centers=LENSLETS_3X3):
    """Segmented tilt: each pixel takes the tilt (t waves, direction center / |max center|) of its nearest lenslet."""
    centers = torch.as_tensor(centers, dtype=grid.xx.dtype)
    lens = torch.stack([(grid.yy - cx) ** 2 + (grid.xx - cy) ** 2 for cx, cy in centers]).argmin(0)
    u = centers / centers.abs().max()
    return -2 * torch.pi * t * (u[lens, 0] * grid.yy + u[lens, 1] * grid.xx)


def defocus(grid, dz_um, n=OPTICS["n_immersion"]):
    """Angular-spectrum defocus k dz sqrt(1 - (r NA / n)^2)."""
    k = 2 * torch.pi * n / OPTICS["wavelength_m"]
    return k * dz_um * 1e-6 * torch.sqrt(torch.clamp(1 - (grid.r * OPTICS["NA"] / n) ** 2, min=0))


def generate_zernike_basis(grid, num_coeffs):
    """First num_coeffs Zernike polynomials, shape (num_coeffs, rows, cols), not normalized (1 at the pupil edge).
    OSA order without piston: index 0 is OSA Z1 (see ZERNIKES for the names)."""
    basis = torch.zeros((num_coeffs, *grid.r.shape), dtype=grid.r.dtype)
    n, m = 1, -1
    for i in range(num_coeffs):
        rad = torch.zeros_like(grid.r)   # radial part
        for q in range((n - abs(m)) // 2 + 1):
            coef = (-1) ** q * math.factorial(n - q) / (
                math.factorial(q) * math.factorial((n + abs(m)) // 2 - q) * math.factorial((n - abs(m)) // 2 - q))
            rad += coef * grid.r ** (n - 2 * q)
        if m < 0:
            basis[i] = rad * torch.sin(m * grid.theta)
        elif m == 0:
            basis[i] = rad
        else:
            basis[i] = rad * torch.cos(m * grid.theta)
        m += 2   # next mode
        if m > n:
            n += 1
            m = -n
    return basis


# Index in generate_zernike_basis. X is along the SLM columns, Y along the rows; 0/45/22 is the orientation in degrees
ZERNIKES = {"TILTX": 0, "TILTY": 1, "AST45": 2, "DEF": 3, "AST0": 4, "TREFX": 5, "COMAX": 6, "COMAY": 7, "TREFY": 8,
            "QUAD22": 9, "SAST45": 10, "SPH": 11, "SAST0": 12, "QUAD0": 13}


def zernike(grid, coeffs):
    """2 pi * sum_i c_i Z_i, each Z_i normalized to RMS 1 over the pupil, so c_i is in waves RMS.
    coeffs: {name or index: c}, e.g. {"SPH": 0.1} or {11: 0.1} (see ZERNIKES), or a list [c_0, c_1, ...]."""
    items = coeffs.items() if isinstance(coeffs, dict) else enumerate(coeffs)
    items = [(int(ZERNIKES.get(i, i)), c) for i, c in items]   # int: index keys from TOML or JSON are strings
    total = torch.zeros_like(grid.r)
    if not items:
        return total
    if min(i for i, _ in items) < 0:
        raise ValueError("Zernike indices must be 0 or more")
    basis = generate_zernike_basis(grid, max(i for i, _ in items) + 1)
    for i, c in items:
        total += c * basis[i] / basis[i][grid.aperture].square().mean().sqrt()
    return 2 * torch.pi * total


PHASES = {f.__name__: f for f in (edof, vpsf, tilt, lightfield, defocus, zernike)}   # usable by name in a design

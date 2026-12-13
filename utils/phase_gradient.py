"""Largest phase ramp of one mask at SLM resolution, compared with the limit of MIN_PIXELS SLM pixels per 2 pi.

    uv run python -m utils.phase_gradient TYPE [ENTRY] [--param NAME=VALUE ...] [--tilt T] [--defocus-um DZ]

TYPE, ENTRY and the options are as in utils/generate_masks.py, with a single entry, tilt and defocus.

Uses the unwrapped phase (devices.slm.build_phase), not the .bmp: the wrapped mask jumps by 2 pi at every wrap, and
ramps steeper than 2 pixels per 2 pi cannot be recovered from it. The WFC is not included.

Run from the project root, for example:
    uv run python -m utils.phase_gradient vpsf original.100 --tilt 25 --defocus-um -75
    uv run python -m utils.phase_gradient vpsf retrained.50_stage_5      # with its learned tilt
    uv run python -m utils.phase_gradient lightfield --param t=40
"""
import argparse

import torch

from devices.slm import build_phase, slm_grid
from utils.generate_masks import load_entries, make_design, parse_param
from utils.optics import PHASES

MIN_PIXELS = 4   # fewest SLM pixels allowed per 2 pi cycle (a ramp of pi/2 rad per pixel)


def phase_ramp(phase, aperture):
    """Ramp at each pixel in rad/pixel: the steeper of the row and column directions, 0 outside the aperture.

    phase: unwrapped, rad. In each direction a pixel takes the smaller of the steps to its two neighbours. On a ramp
    these are equal; at a jump between two segments (e.g. lightfield lenslets) only one is large, so it is ignored.
    Pixels without both neighbours (pupil edge) are skipped in that direction."""
    phase = torch.where(aperture, phase, torch.nan)   # no step across the pupil edge
    ramps = []
    for dim in (0, 1):
        step = phase.diff(dim=dim).abs()
        edge = torch.full_like(phase.narrow(dim, 0, 1), torch.nan)
        ramps.append(torch.minimum(torch.cat([edge, step], dim), torch.cat([step, edge], dim)))
    return torch.fmax(*ramps).nan_to_num(0.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("type", choices=PHASES, help="mask type")
    parser.add_argument("entry", nargs="?", metavar="ENTRY", help="set.name in masks.toml, e.g. original.100")
    parser.add_argument("--param", nargs="+", type=parse_param, default=[], metavar="NAME=VALUE")
    parser.add_argument("--tilt", type=float, help="tilt to add, waves (replaces the entry's own)")
    parser.add_argument("--defocus-um", type=float, help="defocus to add, um (replaces the entry's own)")
    args = parser.parse_args()

    params = load_entries([args.entry])[args.entry] if args.entry else {}
    params = params | dict(args.param)
    for flag, name, key, value in (("--tilt", "tilt", "t", args.tilt),
                                   ("--defocus-um", "defocus", "dz_um", args.defocus_um)):
        if value is not None:
            if args.type == name:
                parser.error(f"type {name} takes its value from --param, not {flag}")
            params[name] = {key: value}

    grid = slm_grid()
    ramp = phase_ramp(build_phase(make_design(args.type, params)), grid.aperture)
    limit = 2 * torch.pi / MIN_PIXELS
    worst = ramp.max().item()
    pixels = 2 * torch.pi / worst if worst else float("inf")
    over = 100 * (ramp > limit)[grid.aperture].double().mean().item()
    print(f"steepest ramp: {worst:.2f} rad/px = {pixels:.2f} px per 2 pi, at r = {grid.r.flatten()[ramp.argmax()]:.2f}")
    print(f"limit:         {limit:.2f} rad/px = {MIN_PIXELS} px per 2 pi")
    print(f"{'ok' if worst <= limit else 'TOO STEEP'}: {over:.2f}% of the pupil is over the limit")

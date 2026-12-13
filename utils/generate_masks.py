"""Generate SLM .bmp masks from a mask type and its parameters.

    uv run python -m utils.generate_masks TYPE [ENTRY ...] [--param NAME=VALUE ...] [--tilt T ...] [--defocus-um DZ ...]
                                           [--out SUBFOLDER]

TYPE    a phase function in utils/optics.py: edof, vpsf, lightfield, tilt, defocus, zernike
ENTRY   saved parameters in masks.toml: original.100, or a whole set: original
--param parameters typed directly; they replace those of the entry
--tilt, --defocus-um   phases added on top (replacing the entry's own); several values give one file per combination
--out   subfolder of slm_masks/ to save in (default: generated)

All phases are summed and wrapped once (devices/slm.py). The WFC and LUT are not in the file: they are applied when
the mask is shown. File name: <type>[_<entry>][_<param><value>][_tilt<t>][_dz<um>].bmp

Run from the project root, for example:
    uv run python -m utils.generate_masks edof original.100 --defocus-um -75 0 75 --out defocused
    uv run python -m utils.generate_masks vpsf original --tilt 0 25 35 45 55 65
    uv run python -m utils.generate_masks vpsf retrained                 # each with its learned tilt
    uv run python -m utils.generate_masks lightfield --param t=40
"""
import argparse
import itertools
import json
import tomllib
from pathlib import Path

from devices.slm import build_mask, save_bmp
from utils.optics import PHASES

ROOT = Path(__file__).resolve().parent.parent
MASKS_FILE = ROOT / "masks.toml"
MASKS_DIR = ROOT / "slm_masks"


def load_entries(names, path=MASKS_FILE):
    """{"set.name": params} from masks.toml, for names given as "set.name" or "set"."""
    with open(path, "rb") as f:
        sets = tomllib.load(f)
    entries = {f"{s}.{name}": params for s, group in sets.items() for name, params in group.items()}
    chosen = {}
    for name in names:
        found = {k: v for k, v in entries.items() if name in (k, k.split(".")[0])}
        if not found:
            raise ValueError(f"{name!r} is not in {path.name}; available: {', '.join(entries)}")
        chosen |= found
    return chosen


def make_design(mask_type, params):
    """{component: params} for devices.slm.build_mask. A parameter named after another phase (e.g. tilt) adds it."""
    added = {k: v for k, v in params.items() if k in PHASES}
    return {mask_type: {k: v for k, v in params.items() if k not in PHASES}, **added}


def parse_param(text):
    """"t=40" -> ("t", 40); lists as weights=[1,2,3]."""
    name, _, value = text.partition("=")
    return name, json.loads(value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("type", choices=PHASES, help="mask type")
    parser.add_argument("entries", nargs="*", metavar="ENTRY", help="set.name or set in masks.toml")
    parser.add_argument("--param", nargs="+", type=parse_param, default=[], metavar="NAME=VALUE")
    parser.add_argument("--tilt", nargs="+", type=float, default=[None], help="tilt(s) to add, waves")
    parser.add_argument("--defocus-um", nargs="+", type=float, default=[None], help="defocus value(s) to add, um")
    parser.add_argument("--out", default="generated", help="output subfolder of slm_masks/ (default: %(default)s)")
    args = parser.parse_args()
    for flag, name, values in (("--tilt", "tilt", args.tilt), ("--defocus-um", "defocus", args.defocus_um)):
        if args.type == name and values != [None]:
            parser.error(f"type {name} takes its value from --param, not {flag}")
    try:
        entries = load_entries(args.entries) if args.entries else {"": {}}
    except ValueError as e:
        parser.error(str(e))

    out = MASKS_DIR / args.out
    out.mkdir(parents=True, exist_ok=True)
    for (entry, params), t, dz in itertools.product(entries.items(), args.tilt, args.defocus_um):
        params = params | dict(args.param)
        if t is not None:
            params["tilt"] = {"t": t}
        if dz is not None:
            params["defocus"] = {"dz_um": dz}
        name = "_".join([args.type] + ([entry.replace(".", "_")] if entry else [])
                        + [f"{k}{v:g}" if isinstance(v, (int, float)) else k for k, v in args.param])
        if "tilt" in params:
            name += f"_tilt{round(params['tilt']['t'], 2):g}"
        if "defocus" in params:
            name += f"_dz{params['defocus']['dz_um']:g}"
        path = out / f"{name}.bmp"
        save_bmp(build_mask(make_design(args.type, params)), path)
        print(f"saved {path}")

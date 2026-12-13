"""Phase of a set of Zernike aberrations on the SLM grid, optionally saved as a .bmp mask.

In other scripts:
    from utils.zernikes import zernike_phase
    phase = zernike_phase({"DEF": 0.5, "SPH": -0.1})   # rad, unwrapped; add other phases, then devices.slm.wrap()
    mask = build_mask({"edof": {"weights": w}, "zernike": {"coeffs": {"DEF": 0.5}}})   # or by name, as any component

From the command line (run from the project root), one .bmp with the sum of the aberrations given:
    uv run python -m utils.zernikes -DEF 0.5
    uv run python -m utils.zernikes -COMAX 0.2 -SPH -0.1

Values are in waves RMS over the pupil (1 = 2 pi rad RMS). X is along the SLM columns, Y along the rows:
    -TILTX  -TILTY     tilt                 -DEF               defocus
    -AST0   -AST45     astigmatism          -COMAX  -COMAY     coma
    -TREFX  -TREFY     trefoil              -SPH               spherical
    -SAST0  -SAST45    2nd astigmatism      -QUAD0  -QUAD22    quadrafoil
--out   subfolder of slm_masks/ to save in (default: zernike)

The polynomials and names are in utils/optics.py (generate_zernike_basis, ZERNIKES, zernike). The WFC and LUT are not
in the file: they are applied when the mask is shown. File name: zernike_<name><value>[_<name><value> ...].bmp
"""
import argparse

from devices.slm import save_bmp, slm_grid, wrap
from utils.generate_masks import MASKS_DIR
from utils.optics import ZERNIKES, zernike


def zernike_phase(coeffs):
    """Unwrapped phase in rad on the SLM grid. coeffs: {name or index: waves RMS}, or a list starting at index 0.
    Only meaningful inside the pupil (slm_grid().aperture); wrap() zeroes the rest."""
    return zernike(slm_grid(), coeffs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ZERNIKES:
        parser.add_argument(f"-{name}", type=float, metavar="WAVES", help="waves RMS")
    parser.add_argument("--out", default="zernike", help="output subfolder of slm_masks/ (default: %(default)s)")
    args = parser.parse_args()
    coeffs = {name: getattr(args, name) for name in ZERNIKES if getattr(args, name) is not None}
    if not coeffs:
        parser.error("give at least one aberration, e.g. -DEF 0.5")

    out = MASKS_DIR / args.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("zernike_" + "_".join(f"{name}{c:g}" for name, c in coeffs.items()) + ".bmp")
    save_bmp(wrap(zernike_phase(coeffs)), path)
    print(f"saved {path}")

"""prepare_submission_figures.py - turn the rendered figures into PLOS ONE submission files.

PLOS ONE requires, for main-article figures:
  TIFF (flattened, no layers or alpha, LZW) or EPS; 300-600 dpi; RGB 8 bit or grayscale;
  width 789-2250 px at 300 dpi (2.63-7.5 in); height at most 2625 px (8.75 in); under 10 MB;
  file named to match the label, e.g. Fig1.tif.
Supporting-information figures are published as provided and are not held to this, but the same
conversion is applied to them for consistency. Only one supporting figure is submitted, the
occupancy grid, as S1 Fig.

This script never redraws. It flattens each rendered TIFF onto white, drops the alpha channel,
re-saves with LZW under the required name, and checks every limit, reporting a PASS or FAIL line
for each file. Nothing is submitted or uploaded by this script.
"""
from pathlib import Path
import sys
from PIL import Image

DPI = 600
MAIN = {"Fig1_representation_154L_A": "Fig1", "Fig2_seeds_and_cost": "Fig2",
        "Fig4_per_location": "Fig3", "Fig3_3d_control": "Fig4",
        "Fig5_test_result": "Fig5", "Fig6_experiment2": "Fig6"}
# The supporting information was renumbered late: the occupancy grid is the only supporting
# figure in the submission, and it is S1 Fig. The five figures below it were cut, and are
# converted into a not_submitted/ subfolder so that nothing can land beside a submitted file.
# Mapping any of them to S1_Fig again would overwrite the occupancy grid.
SI = {"S6_Fig_voxel_grid": "S1_Fig"}
CUT = {"S1_Fig_lr_sweeps": "S1_Fig_lr_sweeps",
       "S2_Fig_overfit_8_proteins": "S2_Fig_overfit_8_proteins",
       "S3_Fig_short_validation": "S3_Fig_short_validation",
       "S4_Fig_escape_attempt": "S4_Fig_escape_attempt",
       "S5_Fig_voided_pilot": "S5_Fig_voided_pilot"}
MIN_W_IN, MAX_W_IN, MAX_H_IN, MAX_MB = 2.63, 7.5, 8.75, 10.0


def convert(src: Path, out: Path, strict: bool) -> bool:
    im = Image.open(src)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        flat = Image.new("RGB", im.size, (255, 255, 255))
        flat.paste(im, mask=im.split()[-1])
        im = flat
    elif im.mode != "RGB":
        im = im.convert("RGB")
    im.save(out, format="TIFF", compression="tiff_lzw", dpi=(DPI, DPI))
    w_in, h_in = im.size[0] / DPI, im.size[1] / DPI
    mb = out.stat().st_size / 1e6
    checks = [("mode RGB", im.mode == "RGB"), ("no alpha", "A" not in im.mode),
              ("width", MIN_W_IN <= w_in <= MAX_W_IN), ("height", h_in <= MAX_H_IN),
              ("size", mb <= MAX_MB)]
    bad = [n for n, ok in checks if not ok]
    verdict = "PASS" if not bad else ("FAIL: " + ", ".join(bad))
    if not strict and bad:
        verdict = "supporting information, not held to the main-figure limits: " + ", ".join(bad)
    print(f"  {out.name:12} {im.mode}  {im.size[0]}x{im.size[1]} px  "
          f"{w_in:.2f}x{h_in:.2f} in @ {DPI} dpi  {mb:.2f} MB  {verdict}")
    return not bad or not strict


def main(src_dir: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = True
    print("Main article figures (PLOS ONE limits enforced):")
    for stem, name in MAIN.items():
        ok &= convert(src_dir / f"{stem}.tiff", out_dir / f"{name}.tif", True)
    print("Supporting information figures:")
    for stem, name in SI.items():
        convert(src_dir / f"{stem}.tiff", out_dir / f"{name}.tif", False)
    cut_dir = out_dir / "not_submitted"
    cut_dir.mkdir(parents=True, exist_ok=True)
    print("Figures cut from the submission, kept for the record:")
    for stem, name in CUT.items():
        src = src_dir / f"{stem}.tiff"
        if src.exists():
            convert(src, cut_dir / f"{name}.tif", False)
    print("\nall main figures pass" if ok else "\nSOME MAIN FIGURES FAIL - fix before submitting")
    return 0 if ok else 1


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    a = sys.argv
    src = Path(a[a.index("--src") + 1]) if "--src" in a else here / "figures"
    out = Path(a[a.index("--out") + 1]) if "--out" in a else here / "figures" / "submission"
    raise SystemExit(main(src, out))

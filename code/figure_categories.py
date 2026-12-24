"""figure_categories.py - which cellular locations the depth maps predict well.

Reads results/cc_category_analysis/{categories.csv, per_term.csv}, written by
cc_category_analysis.py, and draws the per-location figure for the paper.

(A) the locations named in the project's question, average precision against the
    frequency baseline, mean +- sd over the five seeded runs.
(B) every term with at least 20 labelled validation chains, ranked by lift over its
    own baseline, with the extremes named.

No GPU and no model needed: this reads the scored CSVs only.

    python code/figure_categories.py --dpi 600 --formats png,tiff,pdf
"""
import csv
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_paths import RESULTS, RECORDS, FIGURES

# the recorded results of the paper by default; --results reads your own run instead
ANALYSIS = (RESULTS if "--results" in sys.argv else RECORDS) / "cc_category_analysis"
OUTDIR = FIGURES
MIN_CHAINS = 20

PLOS = {
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "font.family": "sans-serif", "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.facecolor": "white",
}

BAR = "#4a6fa5"       # the same blue as the structure panel of Fig 1
BASE = "#b03a2e"      # baseline marker
GREY = "#8a8a8a"


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def draw(dpi=600, formats=("png", "tiff", "pdf")):
    cats = read(ANALYSIS / "categories.csv")
    terms = [r for r in read(ANALYSIS / "per_term.csv")
             if int(r["valid_chains"]) >= MIN_CHAINS]
    terms.sort(key=lambda r: float(r["ap_lift"]))

    fig = plt.figure(figsize=(7.5, 4.2))
    with plt.rc_context(PLOS):
        gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0],
                              left=0.305, right=0.985, bottom=0.11, top=0.90,
                              wspace=0.30)

        # ---- panel A: the locations the project set out to ask about ----
        ax = fig.add_subplot(gs[0, 0])
        rows = sorted(cats, key=lambda r: float(r["ap_mean"]))
        y = range(len(rows))
        ap = [float(r["ap_mean"]) for r in rows]
        sd = [float(r["ap_sd"]) for r in rows]
        base = [float(r["ap_baseline"]) for r in rows]
        ax.barh(list(y), ap, xerr=sd, color=BAR, height=0.62,
                error_kw=dict(ecolor="#2c3e50", lw=0.7, capsize=1.8))
        ax.scatter(base, list(y), marker="|", s=60, color=BASE, zorder=3, lw=1.1)
        ax.set_yticks(list(y))
        ax.set_yticklabels([f"{r['name']}  ({r['valid_chains']})" for r in rows],
                           fontsize=6.8)
        ax.set_xlabel("average precision")
        ax.set_xlim(0, max(a + s for a, s in zip(ap, sd)) * 1.12)
        ax.set_title("A   the locations asked about", loc="left", pad=6)
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.text(0.98, 0.04, "red tick: frequency baseline\nbars: mean of 5 seeds, sd",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6.3,
                color="#333333")

        # ---- panel B: every term with enough chains to judge ----
        ax2 = fig.add_subplot(gs[0, 1])
        lifts = [float(r["ap_lift"]) for r in terms]
        yy = list(range(len(terms)))
        ax2.barh(yy, lifts, color=GREY, height=0.9, linewidth=0)
        ax2.set_yticks([])
        ax2.set_xlabel("lift over the term's own baseline")
        ax2.set_ylim(-1, len(terms))
        ax2.set_title(f"B   all {len(terms)} terms, {MIN_CHAINS}+ chains",
                      loc="left", pad=6)
        for side in ("top", "right", "left"):
            ax2.spines[side].set_visible(False)
        # name only the extremes, placed clear of each other with leader lines
        named = [(len(terms) - 1 - i, terms[len(terms) - 1 - i]["name"])
                 for i in range(5)]
        named += [(i, terms[i]["name"]) for i in (2, 1, 0)]
        slots_top = [len(terms) * 0.99, len(terms) * 0.92, len(terms) * 0.85,
                     len(terms) * 0.78, len(terms) * 0.71]
        slots_bot = [len(terms) * 0.135, len(terms) * 0.075, len(terms) * 0.015]
        slots = slots_top + slots_bot
        xtext = max(lifts) * 1.08
        for (i, name), ys in zip(named, slots):
            if len(name) > 24:
                name = name[:23] + "\u2026"
            ax2.annotate(name, xy=(lifts[i], i), xytext=(xtext, ys),
                         fontsize=6.3, color="#222222", va="center",
                         arrowprops=dict(arrowstyle="-", lw=0.4,
                                         color="#9a9a9a",
                                         shrinkA=1, shrinkB=1))
        ax2.set_xlim(0, max(lifts) * 2.30)
        ax2.text(0.52, 0.44,
                 "all %d score above\ntheir own baseline" % len(terms),
                 transform=ax2.transAxes, ha="left", va="center",
                 fontsize=6.3, color="#333333")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    stem = OUTDIR / "Fig4_per_location"
    for ext in formats:
        p = f"{stem}.{ext}"
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
        fig.savefig(p, dpi=dpi, format=ext, **kw)
        print(f"   {Path(p).name} ({Path(p).stat().st_size/1048576:.1f} MB)")
    plt.close(fig)


def arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


if __name__ == "__main__":
    draw(dpi=int(arg("--dpi", "600")),
         formats=tuple(arg("--formats", "png,tiff,pdf").split(",")))

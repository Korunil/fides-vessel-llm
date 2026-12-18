#!/usr/bin/env python3
"""Draw the nine figures of the FIDES paper (PDF and PNG), in Ocean Engineering style.

File names and figures of the paper:
  fig1_leakage          Fig. 1    official split against the capture-time block split
  fig3_worked_example   Fig. 2    worked example of one vessel (frame 003863)
  fig2_architecture     Fig. 3    architecture of FIDES
  fig4_summary          Fig. 4    accuracy, absent citations, causal test and operator correction
  fig6_dial             Fig. 5    evidence dial (accuracy against tier A share over the residual penalty)
  fig8_risk_coverage    Fig. 6    risk-coverage curves for abstention
  fig7_overlap          Fig. 7    accuracy against box overlap, with examples
  fig9_failure_examples Fig. D.1  misclassified vessels with and without recovery by operator correction
  fig5_logit_lens       Fig. F.1  probe against class-word readout over layers

Usage, from the result files and the SeaShips frames (see RUN.md):
    python figures/make_figures.py --per-crop per_crop_figures.csv --logit-lens fig4_logit_lens.csv \
        --extra evidence_per_crop_extra.csv --frames <folder with <img_id>.jpg and <img_id>.xml> --out figures_out

Without --per-crop and --extra, the script draws from the data tables in this folder; image panels then need
--frames or a frames_cache folder of crops. Sizes follow Elsevier guidelines (single column 90 mm, double 190 mm).
Requires Python >= 3.8, matplotlib, numpy, pandas, Pillow.
"""
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image

MM = 1 / 25.4
COL1, COL2 = 90 * MM, 190 * MM          # Elsevier single- and double-column widths (inches)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.65,
    "lines.linewidth": 1.35,
    "lines.markersize": 4.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "legend.frameon": True,
    "legend.framealpha": 0.96,
    "legend.edgecolor": "#B8C2CC",
    "legend.fancybox": False,
    "patch.linewidth": 0.6,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
    "axes.unicode_minus": True,
})

# Restrained maritime-journal color palette (colorblind-safe)
BLUE = "#1B4F72"        # primary FIDES accent (deep maritime navy)
BLUE_BG = "#EEF4FA"     # soft tint for evidence route panel
GREY = "#6C757D"        # secondary neutral slate
LGREY = "#CED6DF"       # light baseline neutral
GRID = "#E3E8EE"        # subtle background gridline
ORANGE = "#C85A17"      # intervention / contrast / alert accent
INK = "#111111"         # primary dark ink
TGT = "#009ADE"         # target vessel bounding box (cyan)
OTH = "#FF8C00"         # overlapping vessel bounding box (amber-orange)
CROP_PAD = 0.05

CUES = ["H1", "H2", "H4", "S1", "S2", "S3", "S4", "G3", "G4", "C1", "C2", "C3", "C4", "L1", "F1", "F2"]
ORDER = ["0", "<10", "10–30", "30–60", "≥60"]


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {name}.{{pdf,png}}")


def plabel(ax, s: str, x=-0.02, y=1.04, ha="right"):
    """Panel label (a), (b), ... outside top-left corner."""
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold",
            color=INK, ha=ha, va="bottom")


def style_bar_axes(ax, xmax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", top=False, direction="out")
    ax.tick_params(axis="y", length=0, right=False)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID, linewidth=0.55, linestyle="-")
    ax.set_xlim(0, xmax)


def hbars(ax, labels, vals, colors, highlight_mask, xlabel, xmax, fmt="{:.1f}%"):
    y = np.arange(len(vals))
    ax.barh(y, vals, color=colors, height=0.56, edgecolor=INK, linewidth=0.55, zorder=3)
    for yi, v, hi in zip(y, vals, highlight_mask):
        ax.text(v + xmax * 0.018, yi, fmt.format(v), va="center", ha="left",
                fontsize=7.2, fontweight="bold" if hi else "normal",
                color=BLUE if hi else "0.25")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    style_bar_axes(ax, xmax)


# ------------------------------------------------------------------ fig4_summary (double column)
def fig4_summary(out: Path):
    """Headline findings on the proposed capture-time block split."""
    fig, axs = plt.subplots(
        2, 2, figsize=(COL2, 2.95),
        gridspec_kw=dict(wspace=0.56, hspace=0.72),
    )
    hbars(
        axs[0, 0],
        ["Free answer\n(first token)", "Probe on\nLLM state", "FIDES"],
        [41.5, 81.9, 82.7],
        [LGREY, LGREY, BLUE],
        [False, False, True],
        "Accuracy on seed-0 test set (%)",
        102,
    )
    axs[0, 0].set_xticks([0, 20, 40, 60, 80, 100])

    hbars(
        axs[0, 1],
        ["Free-text\ncitations", "FIDES\ncitations"],
        [40.2, 11.6],
        [LGREY, BLUE],
        [False, True],
        "Cited features absent from image (%)",
        52,
    )
    axs[0, 1].set_xticks([0, 10, 20, 30, 40, 50])

    hbars(
        axs[1, 0],
        ["Cited cues\nswitched", "Other present\ncues switched"],
        [36.9, 1.6],
        [BLUE, LGREY],
        [True, False],
        "Answers changed (%)",
        52,
    )
    axs[1, 0].set_xticks([0, 10, 20, 30, 40, 50])

    hbars(
        axs[1, 1],
        ["Before\ncorrection", "After\ncorrection"],
        [82.0, 87.2],
        [LGREY, BLUE],
        [False, True],
        "Accuracy on annotated test crops (%)",
        104,
    )
    axs[1, 1].set_xticks([0, 20, 40, 60, 80, 100])

    for ax, s_ in zip(axs.ravel(), "abcd"):
        plabel(ax, s_, x=-0.04, y=1.06)

    save(fig, out, "fig4_summary")


# ------------------------------------------------------------------ fig1_leakage (double column)
def fig1_leakage(out: Path):
    """(a) Official vs. capture-time block split schematic; (b) test accuracy and rank inversion."""
    fig = plt.figure(figsize=(COL2, 2.65))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.18], wspace=0.24)

    # (a) Schematic
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 31.8)
    ax.set_ylim(-0.75, 9.6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(top=False, right=False)
    for sp in ax.spines.values():
        sp.set_edgecolor("#8A96A3")
        sp.set_linewidth(0.6)

    rng = np.random.default_rng(3)
    passages = [(5.8, 8), (15.0, 7), (23.2, 8)]

    # Soft block enclosures on the Block row showing grouped capture blocks
    for pi, (x0, n) in enumerate(passages):
        bw = (n - 1) * 0.95 + 0.74 + 0.46
        ax.add_patch(FancyBboxPatch(
            (x0 - 0.23, 1.25), bw, 1.80,
            boxstyle="round,pad=0.0,rounding_size=0.3",
            fc=BLUE_BG if pi == 1 else "#F4F6F8",
            ec=BLUE if pi == 1 else "#A9B5C2",
            lw=0.65, ls="--", zorder=1,
        ))

    for row, y in (("Official", 5.25), ("Block", 1.50)):
        ax.text(0.65, y + 0.65, row, ha="left", va="center", fontsize=8, fontweight="bold", color=INK)
        for pi, (x0, n) in enumerate(passages):
            for k in range(n):
                is_test = (rng.random() < 0.5) if row == "Official" else (pi == 1)
                ax.add_patch(Rectangle(
                    (x0 + k * 0.95, y), 0.74, 1.30,
                    fc=BLUE if is_test else LGREY,
                    ec="white", lw=0.25, zorder=2,
                ))

    # Top header + individual passage brackets and labels in clean reading order
    x_first = passages[0][0]
    x_last = passages[-1][0] + (passages[-1][1] - 1) * 0.95 + 0.74
    ax.text(16.2, 8.65, "Vessel passages (similar frames, seconds apart)",
            ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="0.2")

    for pi, (x0, n) in enumerate(passages, start=1):
        x1 = x0 + (n - 1) * 0.95 + 0.74
        xm = 0.5 * (x0 + x1)
        ax.annotate(
            "", xy=(x1, 7.10), xytext=(x0, 7.10),
            arrowprops=dict(arrowstyle="|-|", lw=0.65, color=GREY, mutation_scale=2.2),
        )
        ax.text(xm, 7.38, f"Passage {pi}", ha="center", va="bottom", fontsize=6.4, color="0.3")

    ax.annotate(
        "", xy=(30.8, 0.32), xytext=(5.7, 0.32),
        arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=7),
    )
    ax.text(30.8, -0.02, "capture time", ha="right", va="top", fontsize=6.9, color="0.2")

    # Legend strip between Official and Block rows
    ax.add_patch(Rectangle((19.5, 3.72), 0.75, 0.58, fc=LGREY, ec=INK, lw=0.35))
    ax.text(20.5, 4.01, "train / val", fontsize=6.9, va="center", color="0.2")
    ax.add_patch(Rectangle((26.4, 3.72), 0.75, 0.58, fc=BLUE, ec=INK, lw=0.35))
    ax.text(27.4, 4.01, "test", fontsize=6.9, va="center", color=BLUE, fontweight="bold")
    plabel(ax, "a", x=0.0, y=1.03, ha="left")

    # (b) Slopegraph showing rank inversion
    axb = fig.add_subplot(gs[1])
    axb.set_axisbelow(True)
    axb.yaxis.grid(True, color=GRID, lw=0.55)
    data = [
        ("1-NN lookup", 97.2, 78.5, ORANGE, 1.65, 4, "-"),
        ("FIDES", 96.2, 83.3, BLUE, 1.80, 5, "-"),
        ("LLM-state probe", 90.5, 82.3, GREY, 1.0, 2, "-"),
        ("DINOv2 probe", 93.6, 80.7, GREY, 1.0, 2, "-"),
        ("Cue-only", 82.8, 74.8, GREY, 1.0, 2, "--"),
    ]
    for name, a, b, c, lw, zo, ls in data:
        axb.plot([0, 1], [a, b], ls=ls, marker="o", color=c, lw=lw, ms=3.8, mec="white", mew=0.4, zorder=zo)

    # Left labels (official split)
    axb.text(-0.09, 98.1, "1-NN (97.2%)", ha="right", va="center", fontsize=6.3, color=ORANGE, fontweight="bold")
    axb.text(-0.09, 95.7, "FIDES (96.2%)", ha="right", va="center", fontsize=6.3, color=BLUE, fontweight="bold")
    axb.text(-0.09, 92.0, "Probes (90.5–93.6%)", ha="right", va="center", fontsize=5.9, color=GREY)
    axb.text(-0.09, 82.8, "Cue-only† (82.8%)", ha="right", va="center", fontsize=6.1, color=GREY)

    # Right labels (block split) — nudged vertically for clean separation with short leader ticks where needed
    axb.plot([1.03, 1.08], [83.3, 84.5], color=BLUE, lw=0.5, zorder=2)
    axb.text(1.10, 84.6, "FIDES (83.3%)", ha="left", va="center", fontsize=6.2, color=BLUE, fontweight="bold")
    axb.text(1.10, 82.3, "LLM-state probe (82.3%)", ha="left", va="center", fontsize=5.8, color=GREY)
    axb.plot([1.03, 1.08], [80.7, 80.3], color=GREY, lw=0.45, zorder=2)
    axb.text(1.10, 80.2, "DINOv2 probe (80.7%)", ha="left", va="center", fontsize=5.8, color=GREY)
    axb.plot([1.03, 1.08], [78.5, 78.1], color=ORANGE, lw=0.5, zorder=2)
    axb.text(1.10, 78.0, "1-NN (78.5%)", ha="left", va="center", fontsize=6.2, color=ORANGE, fontweight="bold")
    axb.text(1.10, 74.8, "Cue-only† (74.8%)", ha="left", va="center", fontsize=6.1, color=GREY)

    axb.set_xticks([0, 1], ["Official split", "Block split"])
    axb.set_xlim(-1.60, 2.85)
    axb.set_ylim(72, 100.5)
    axb.set_ylabel("Test accuracy (%)")
    axb.tick_params(axis="x", top=False)
    plabel(axb, "b", x=-0.02, y=1.03)

    save(fig, out, "fig1_leakage")


# ------------------------------------------------------------------ fig2_architecture (double column)
def _rbox(ax, x, y, w, h, text, fc="white", ec=INK, lw=0.7, fs=6.4, weight="normal", ls="-", r=0.8):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        fc=fc, ec=ec, lw=lw, ls=ls, zorder=2,
    ))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, linespacing=1.28, fontweight=weight, color=INK, zorder=3)


def _arr(ax, *pts, color=INK, lw=0.75, ls="-"):
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=4)
    ax.add_patch(FancyArrowPatch(
        pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7.5,
        lw=lw, ls=ls, color=color, shrinkA=0, shrinkB=0, zorder=4,
    ))


def fig2_architecture(out: Path):
    """End-to-end FIDES architecture schematic (zero label/border collisions)."""
    fig, ax = plt.subplots(figsize=(COL2, 3.75))
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 55)
    ax.axis("off")
    fs = 6.3

    # Training-only teacher (top dashed)
    ax.add_patch(FancyBboxPatch(
        (21.6, 43.8), 19.8, 9.8,
        boxstyle="round,pad=0.0,rounding_size=0.8",
        fc="white", ec=GREY, lw=0.75, ls="--", zorder=2,
    ))
    ax.text(31.5, 48.7, "Teacher (training only):\n16 structural yes/no\nquestions, one pass each",
            ha="center", va="center", fontsize=6.0, color="0.28", linespacing=1.25, zorder=3)
    _arr(ax, (31.5, 43.8), (31.5, 36.2), color=GREY, lw=0.75)
    ax.text(32.3, 41.2, "distilled", fontsize=6.0, color="0.3", va="center", ha="left")

    # Operator edit (orange dashed)
    ax.annotate(
        "Operator sets a cue\nto present or absent",
        xy=(50.8, 36.2), xytext=(50.8, 53.3),
        ha="center", va="top", fontsize=6.3, color=ORANGE, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", lw=0.95, color=ORANGE, ls="--", mutation_scale=8),
        zorder=5,
    )

    # Background group panels
    ax.add_patch(FancyBboxPatch(
        (25.0, 23.2), 47.2, 16.4,
        boxstyle="round,pad=0.0,rounding_size=1.0",
        fc=BLUE_BG, ec=BLUE, lw=0.8, ls="--", zorder=1,
    ))
    ax.text(71.3, 38.9, "Evidence route", fontsize=7.0, color=BLUE, va="top", ha="right", fontweight="bold", zorder=3)

    ax.add_patch(FancyBboxPatch(
        (25.0, 0.8), 47.2, 20.2,
        boxstyle="round,pad=0.0,rounding_size=1.0",
        fc="#F4F5F7", ec=GREY, lw=0.8, ls="--", zorder=1,
    ))
    ax.text(71.3, 20.3, "Residual", fontsize=7.0, color="0.28", va="top", ha="right", fontweight="bold", zorder=3)

    # Input and frozen backbone
    _rbox(ax, 0.5, 17.0, 7.6, 8.2, "Vessel\ncrop", fs=fs, weight="bold")
    _rbox(ax, 10.0, 10.0, 11.4, 22.0,
          "Frozen\nmultimodal\nLLM\n(Qwen3-VL-2B)\n\nclass prompt,\none forward\npass",
          fc="#EBEFF3", fs=fs)
    _arr(ax, (8.1, 21.1), (10.0, 21.1))

    # Evidence route inner boxes
    _rbox(ax, 26.5, 25.0, 13.4, 11.0, "Cue heads\n(ridge on\nlayer-16 image\ntokens)", fs=fs)
    _rbox(ax, 43.2, 25.0, 13.6, 11.0, "16 cue values $\\mathbf{c}$\n(calibrated;\nnone names a\ntarget class)", fs=fs)
    _rbox(ax, 60.4, 25.0, 10.8, 11.0, "Linear route\n$W_E$ (trained\nwith simulated\ncorrections)", fs=fs)

    _arr(ax, (21.4, 28.0), (23.3, 28.0), (23.3, 30.5), (26.5, 30.5))
    ax.text(23.1, 26.8, "$\\bar{\\mathbf{h}}_{16}$", fontsize=6.4, ha="center", va="top", color=INK)
    _arr(ax, (39.9, 30.5), (43.2, 30.5))
    ax.text(41.55, 31.4, "$\\hat{\\mathbf{t}}$", fontsize=6.6, ha="center", va="bottom", color=INK)
    _arr(ax, (56.8, 30.5), (60.4, 30.5))
    ax.text(58.6, 31.4, "$\\tilde{\\mathbf{c}}$", fontsize=6.6, ha="center", va="bottom", color=INK)

    # Residual inner boxes
    _rbox(ax, 26.5, 11.6, 13.6, 7.2, "Hidden states,\nclass-word scores", fs=fs)
    _rbox(ax, 26.5, 2.4, 13.6, 7.2, "DINOv2-giant\nimage embedding", fs=fs)
    _rbox(ax, 52.8, 5.0, 17.4, 11.0, "Linear residual $W_R$\n(fitted after the route\nis frozen; penalty $\\lambda$)", fs=fs)

    _arr(ax, (21.4, 15.2), (26.5, 15.2))
    _arr(ax, (4.3, 17.0), (4.3, 6.0), (26.5, 6.0))
    _arr(ax, (40.1, 15.2), (48.0, 15.2), (48.0, 12.1), (52.8, 12.1))
    _arr(ax, (40.1, 6.0), (48.0, 6.0), (48.0, 8.9), (52.8, 8.9))
    ax.text(50.3, 10.5, "$\\mathbf{r}$", fontsize=6.6, ha="center", va="center", color=INK)

    # Additive sum node
    sum_x, sum_y = 78.0, 20.0
    ax.add_patch(plt.Circle((sum_x, sum_y), 1.85, fc="white", ec=INK, lw=0.8, zorder=4))
    ax.text(sum_x, sum_y, "+", ha="center", va="center", fontsize=9.5, fontweight="bold", zorder=5)

    _arr(ax, (71.2, 30.5), (sum_x, 30.5), (sum_x, sum_y + 1.85))
    ax.text(75.2, 31.3, "$\\mathbf{z}^E$", fontsize=7.0, ha="center", va="bottom", color=BLUE)

    _arr(ax, (70.2, 10.5), (sum_x, 10.5), (sum_x, sum_y - 1.85))
    ax.text(76.8, 8.7, "$W_R\\mathbf{r}+\\mathbf{b}_R$", fontsize=6.2, ha="center", va="top", color=INK)

    # Decision and Answer boxes
    _rbox(ax, 81.6, 8.8, 9.2, 22.4,
          "Decision\n\nclass $k^*$ =\nargmax $\\mathbf{z}$\n\ntier A if $\\mathbf{z}^E$\ngives $k^*$,\nelse B\n\nconfidence;\nabstain if low",
          fs=5.9)
    _arr(ax, (sum_x + 1.85, sum_y), (81.6, sum_y))
    ax.text(80.7, sum_y + 0.8, "$\\mathbf{z}$", fontsize=6.6, ha="center", va="bottom", color=INK)

    _rbox(ax, 92.6, 5.2, 9.0, 29.6,
          "Answer\n(JSON)\n\nclass $k^*$\n(direct, or\nLLM-written\nname)\n\ncited cues,\ntier,\nconfidence\n(added by\nthe system)",
          fc="#EBEFF3", fs=5.8)
    _arr(ax, (90.8, sum_y), (92.6, sum_y))

    save(fig, out, "fig2_architecture")


# ------------------------------------------------------------------ worked-example row helper (fig3, fig9)
def _draw_worked_row(fig, gs_row, cues_df: pd.DataFrame, ann_df: pd.DataFrame,
                     crop_img: Image.Image, crop_id: str, letters=("a", "b", "c"),
                     show_xlabels=True, row_header=None):
    """Draw one 3-panel worked-example row: (crop + metadata card) | (16 cue bars) | (predicted -> annotated)."""
    a = cues_df.set_index("crop_id").loc[crop_id]
    ann = ann_df.set_index("crop_id").loc[crop_id]
    pred = np.array([float(a[c]) for c in CUES])
    cited = str(a["cited"]).split() if isinstance(a["cited"], str) else []
    corr = np.array([1.0 if ann[c] == "P" else 0.0 if ann[c] == "A" else p for c, p in zip(CUES, pred)])
    crossed_cues = [c for c, p0, p1 in zip(CUES, pred, corr)
                    if ann[c] != "N" and ((p0 > 0.5 and p1 == 0.0) or (p0 <= 0.5 and p1 == 1.0))]

    gs = gs_row.subgridspec(1, 3, width_ratios=[1.38, 1.05, 1.25], wspace=0.40)

    # Panel 1: crop + structured metadata card
    ga = gs[0].subgridspec(2, 1, height_ratios=[0.95, 1.48], hspace=0.10)
    axi = fig.add_subplot(ga[0])
    axi.imshow(crop_img)
    axi.set_xticks([]); axi.set_yticks([])
    for s in axi.spines.values():
        s.set_edgecolor(TGT); s.set_linewidth(1.25)
    title_str = f"Crop given to the model (frame {crop_id[:6]})"
    if row_header:
        title_str = f"{row_header} (frame {crop_id[:6]})"
    axi.set_title(title_str, fontsize=6.6, loc="left", pad=3)
    plabel(axi, letters[0], x=-0.02, y=1.06)

    axt = fig.add_subplot(ga[1]); axt.axis("off")
    tti_val = str(a["tti_answer"])
    tti_correct = (tti_val == str(a["label"]))
    init_correct = (str(a["answer"]) == str(a["label"]))
    tti_col = BLUE if (init_correct and tti_correct) else (ORANGE if tti_correct else "#8B2635")
    ans_col = BLUE if init_correct else "#8B2635"

    rows = [
        ("Label", str(a["label"]), INK, "bold"),
        ("FIDES answer", str(a["answer"]), ans_col, "bold"),
        ("Evidence route", str(a["evidence_route"]), INK, "normal"),
        ("Tier", str(a["tier"]), INK, "bold"),
        ("Confidence", f"{float(a['confidence']):.3f}", INK, "normal"),
        ("Cited cues", ", ".join(cited) if cited else "none", BLUE, "bold"),
        ("After correction", tti_val, tti_col, "bold"),
    ]
    axt.add_patch(FancyBboxPatch(
        (0.0, 0.02), 0.99, 0.95,
        boxstyle="round,pad=0.0,rounding_size=0.03",
        fc="#F8FAFC", ec="#D2DCE6", lw=0.6, transform=axt.transAxes,
    ))
    y_positions = [0.89, 0.74, 0.61, 0.48, 0.35, 0.22, 0.09]
    for ysep in (0.815, 0.155):
        axt.plot([0.04, 0.95], [ysep, ysep], color="#DCE3EB", lw=0.55, transform=axt.transAxes)
    for (k, v, col, wt), yy in zip(rows, y_positions):
        axt.text(0.05, yy, k + ":", fontsize=6.5, va="center", ha="left", color="0.32", transform=axt.transAxes)
        axt.text(0.46, yy, v, fontsize=6.5, va="center", ha="left", color=col, fontweight=wt, transform=axt.transAxes)

    # Panel 2: calibrated cue probabilities
    y = np.arange(len(CUES))
    axb = fig.add_subplot(gs[1])
    cols = [BLUE if c in cited else LGREY for c in CUES]
    axb.set_axisbelow(True)
    axb.xaxis.grid(True, color=GRID, lw=0.5)
    axb.barh(y, pred, color=cols, height=0.64, edgecolor=INK, linewidth=0.45, zorder=3)
    axb.axvline(0.5, color=GREY, lw=0.75, ls=":", zorder=2)
    axb.set_yticks(y, CUES)
    axb.set_ylim(len(CUES) - 0.5, -0.5)
    axb.set_xlim(0, 1.0)
    axb.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axb.tick_params(axis="y", length=0, right=False)
    axb.tick_params(axis="x", top=False, direction="out")
    axb.spines["top"].set_visible(False)
    axb.spines["right"].set_visible(False)
    if show_xlabels:
        axb.set_xlabel("Calibrated cue value $c_j(x)$")
    h_b = [Patch(fc=BLUE, ec=INK, lw=0.45, label="Cited"),
           Patch(fc=LGREY, ec=INK, lw=0.45, label="Uncited / gated")]
    axb.legend(handles=h_b, loc="lower right", fontsize=5.7, handlelength=1.1, borderpad=0.35, frameon=True)
    plabel(axb, letters[1], x=-0.04, y=1.03)

    # Panel 3: predicted -> annotated cue values
    axc = fig.add_subplot(gs[2])
    axc.set_axisbelow(True)
    axc.xaxis.grid(True, color=GRID, lw=0.5)
    for yi, p0, p1, c in zip(y, pred, corr, CUES):
        changed = abs(p1 - p0) > 1e-9
        flips = c in crossed_cues
        if changed:
            axc.annotate(
                "", xy=(p1, yi), xytext=(p0, yi),
                arrowprops=dict(arrowstyle="-|>", lw=0.95 if flips else 0.75,
                                color=ORANGE if flips else GREY, mutation_scale=6.5),
                zorder=3,
            )
        axc.plot(p0, yi, "o", ms=3.3, color=GREY, zorder=4)
        if changed:
            axc.plot(p1, yi, "o", ms=3.5, color=ORANGE if flips else GREY, mfc="white", mew=0.9, zorder=5)
        axc.text(1.07, yi, ann[c], fontsize=6.2, va="center", ha="left",
                 color=ORANGE if flips else "0.35",
                 fontweight="bold" if flips else "normal")

    axc.axvline(0.5, color=GREY, lw=0.75, ls=":", zorder=2)
    axc.set_yticks(y, CUES)
    axc.set_ylim(len(CUES) - 0.5, -0.5)
    axc.set_xlim(-0.05, 1.05)
    axc.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axc.tick_params(axis="y", length=0, right=False)
    axc.tick_params(axis="x", top=False, direction="out")
    axc.spines["top"].set_visible(False)
    axc.spines["right"].set_visible(False)
    if show_xlabels:
        axc.set_xlabel("Cue value: predicted $\\rightarrow$ annotated")
    axc.text(1.06, -0.95, "P/A/N", fontsize=6.0, ha="left", va="center", color="0.3", fontweight="bold")
    for c in crossed_cues:
        i = CUES.index(c)
        axc.add_patch(Rectangle((-0.04, i - 0.44), 1.08, 0.88, fill=False, ec=ORANGE, lw=0.7, ls="--", zorder=2))

    if crossed_cues:
        h_c = [
            Line2D([0], [0], marker="o", color="none", mfc=GREY, mec=GREY, ms=3.5, label="Predicted"),
            Line2D([0], [0], marker="o", color="none", mfc="white", mec=ORANGE, mew=0.9, ms=3.5, label="Flipped (crosses 0.5)"),
        ]
    else:
        h_c = [
            Line2D([0], [0], marker="o", color="none", mfc=GREY, mec=GREY, ms=3.5, label="Predicted"),
            Line2D([0], [0], marker="o", color="none", mfc="white", mec=GREY, mew=0.9, ms=3.5, label="Annotated (same side)"),
        ]
    axc.legend(handles=h_c, loc="lower right", fontsize=5.5, handletextpad=0.35, borderpad=0.35, frameon=True)
    plabel(axc, letters[2], x=-0.04, y=1.03)


# ------------------------------------------------------------------ fig3_worked_example (double column)
def fig3_worked_example(out: Path, cues_df: pd.DataFrame, ann_df: pd.DataFrame, crop_img: Image.Image, crop_id="003863_0"):
    """Nominal Tier A worked example (frame 003863): FIDES and all decidable cues correct."""
    fig = plt.figure(figsize=(COL2, 3.15))
    gs_outer = fig.add_gridspec(1, 1)
    _draw_worked_row(fig, gs_outer[0], cues_df, ann_df, crop_img, crop_id,
                     letters=("a", "b", "c"), show_xlabels=True)
    save(fig, out, "fig3_worked_example")


# ------------------------------------------------------------------ fig9_failure_examples (double column, 2 rows)
def fig9_failures(out: Path, cues_df: pd.DataFrame, ann_df: pd.DataFrame,
                  crop_recovered: Image.Image, crop_unrecovered: Image.Image,
                  cid_recovered="004075_0", cid_unrecovered="006437_0"):
    """Appendix D diagnostic examples: (a-c) initial error rescued by operator correction; (d-f) unrecovered error."""
    fig = plt.figure(figsize=(COL2, 6.45))
    gs_outer = fig.add_gridspec(2, 1, hspace=0.34)
    _draw_worked_row(fig, gs_outer[0], cues_df, ann_df, crop_recovered, cid_recovered,
                     letters=("a", "b", "c"), show_xlabels=True,
                     row_header="Rescued by correction")
    _draw_worked_row(fig, gs_outer[1], cues_df, ann_df, crop_unrecovered, cid_unrecovered,
                     letters=("d", "e", "f"), show_xlabels=True,
                     row_header="Unrecovered after correction")
    save(fig, out, "fig9_failure_examples")


# ------------------------------------------------------------------ fig5_logit_lens (double column)
def fig5_logit_lens(out: Path, path: Path):
    """(a) Linear-probe vs. class-word readout accuracy across layers; (b) predicted class distribution."""
    ll = pd.read_csv(path)
    classes = ["ore_carrier", "bulk_cargo_carrier", "general_cargo_ship",
               "container_ship", "fishing_boat", "passenger_ship"]
    names = ["Ore carrier", "Bulk cargo carrier", "General cargo ship",
             "Container ship", "Fishing boat", "Passenger ship"]
    okabe = ["#E69F00", "#0072B2", "#56B4E9", "#009E73", "#CC79A7", "#999999"]
    L = ll.layer.to_numpy()

    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.45), gridspec_kw=dict(wspace=0.28, width_ratios=[1.05, 1.32]))

    a.set_axisbelow(True)
    a.yaxis.grid(True, color=GRID, lw=0.55)
    a.plot(L, ll.probe_acc * 100, "-s", color=BLUE, ms=3.8, lw=1.45, label="Linear probe (represented)", zorder=3)
    a.plot(L, ll.readout_acc * 100, "--o", color=ORANGE, ms=3.8, lw=1.45, mfc="white", mew=1.0,
           label="Class-word readout (said)", zorder=3)
    a.axhline(41.5, color=GREY, lw=0.8, ls=":", zorder=2)
    a.text(4.6, 43.2, "First generated answer (41.5%)", ha="left", va="bottom", fontsize=6.3, color="0.28")
    a.set_xlabel("Layer")
    a.set_ylabel("Accuracy (%)")
    a.set_ylim(0, 108)
    a.set_yticks([0, 20, 40, 60, 80, 100])
    a.set_xlim(-1.5, 29.5)
    a.set_xticks(L)
    a.legend(loc="upper left", bbox_to_anchor=(0.02, 0.99), fontsize=6.4, borderpad=0.35)
    plabel(a, "a", x=-0.02, y=1.03)

    x = np.arange(len(L))
    bottom = np.zeros(len(L))
    for c, n, col in zip(classes, names, okabe):
        v = ll[f"share_{c}"].to_numpy() * 100
        b.bar(x, v, bottom=bottom, color=col, width=0.70, label=n, edgecolor="white", linewidth=0.35)
        bottom += v
    b.set_xticks(x, [str(int(v)) for v in L])
    b.set_xlabel("Layer")
    b.set_ylabel("Crops read as each class (%)")
    b.set_ylim(0, 100)
    b.set_xlim(-0.6, len(L) - 0.4)
    b.tick_params(axis="x", top=False)
    b.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=6.7, handlelength=1.2)
    plabel(b, "b", x=-0.02, y=1.03)

    save(fig, out, "fig5_logit_lens")


# ------------------------------------------------------------------ fig6_dial (single column)
def fig6_dial(out: Path):
    """Accuracy vs. tier A share across residual L2 penalty lambda (mean of five block splits)."""
    acc = [84.3, 84.2, 83.7, 83.0, 80.7, 76.5, 73.3]
    tA = [78.8, 79.1, 79.8, 81.7, 85.3, 91.4, 95.5]
    corr = [86.4, 86.5, 87.7, 87.0, 87.4, 84.4, 80.3]

    fig, ax = plt.subplots(figsize=(COL1, 2.65))
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, lw=0.5)
    ax.axhline(85.3, color=GREY, lw=0.9, ls=":", zorder=2)
    ax.text(99.4, 85.75, "Feature-matched\nrepair (85.3%)", ha="right", va="bottom", fontsize=6.1, color="0.28", linespacing=1.15)

    ax.plot(tA, corr, "-^", color=ORANGE, ms=4.0, lw=1.4, label="After operator correction", zorder=3)
    ax.plot(tA, acc, "-o", color=BLUE, ms=4.0, lw=1.45, label="FIDES", zorder=4)

    ax.scatter([tA[2], tA[3]], [acc[2], acc[3]], s=58, facecolors="none", edgecolors=BLUE,
               linewidths=0.9, zorder=5)

    ax.annotate("$\\lambda=0$", (tA[0], acc[0]), xytext=(-6, -12), textcoords="offset points", ha="center", fontsize=6.4)
    ax.annotate("$\\lambda=10^{-3}$", (tA[4], acc[4]), xytext=(5, 3), textcoords="offset points", ha="left", fontsize=6.4)
    ax.annotate("$\\lambda=10^{-1}$", (tA[6], acc[6]), xytext=(-5, -2), textcoords="offset points", ha="right", va="top", fontsize=6.4)
    ax.annotate(
        "Operating point\n($\\lambda=10^{-5}$ or $10^{-4}$)",
        xy=(0.5 * (tA[2] + tA[3]), 0.5 * (acc[2] + acc[3]) - 0.25), xytext=(80.8, 76.2),
        fontsize=6.3, ha="center", va="center", color=BLUE,
        arrowprops=dict(arrowstyle="-|>", lw=0.65, color=BLUE, mutation_scale=6),
    )

    ax.set_xlabel("Tier A share: answers the evidence route gives on its own (%)", fontsize=6.7)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlim(76, 100)
    ax.set_ylim(70, 90)
    ax.minorticks_on()
    ax.legend(loc="lower left", borderaxespad=0.55, fontsize=6.5)

    save(fig, out, "fig6_dial")


# ------------------------------------------------------------------ per-crop helpers
def overlap_bins(pc, n_boot=2000, seed=0):
    cs = pc.covered_share.fillna(0).to_numpy()
    pc = pc.assign(obin=np.select([cs == 0, cs < .10, cs < .30, cs < .60], ORDER[:4], default=ORDER[4]))
    rng = np.random.default_rng(seed)
    num = np.zeros((n_boot, 5)); den = np.zeros((n_boot, 5))
    for _, g in pc.groupby("seed"):
        blocks = np.sort(g.block.unique()); bi = np.searchsorted(blocks, g.block.to_numpy())
        oi = pd.Categorical(g.obin, categories=ORDER).codes
        C = np.zeros((len(blocks), 5)); N = np.zeros((len(blocks), 5))
        np.add.at(C, (bi, oi), g.correct.to_numpy()); np.add.at(N, (bi, oi), 1)
        W = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=n_boot)
        num += W @ C; den += W @ N
    point = pc.groupby("obin").correct.mean().reindex(ORDER).to_numpy() * 100.0
    n = pc.groupby("obin").size().reindex(ORDER).to_numpy()
    lo, hi = np.percentile(num / den, [2.5, 97.5], axis=0) * 100.0
    return point, lo, hi, [f"{m / 1000:.1f}k" for m in n]


def voc_boxes(xml_path):
    root = ET.parse(xml_path).getroot()
    out = []
    for o in root.findall("object"):
        b = o.find("bndbox")
        out.append((o.findtext("name"), tuple(int(float(b.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))))
    return out


# ------------------------------------------------------------------ fig7_overlap (double column)
def fig7_overlap(out: Path, bins_data, examples_records):
    """(a) FIDES accuracy vs. target box covered share; (b-d) three coastal overlap examples."""
    point, lo, hi, n_labels = bins_data
    k = len(examples_records)
    fig = plt.figure(figsize=(COL2, max(2.85, 0.45 + 1.28 * k)))
    gs0 = fig.add_gridspec(1, 2, width_ratios=[0.88, 2.52], wspace=0.19)
    gs = gs0[1].subgridspec(k, 2, width_ratios=[0.84, 1.68], wspace=0.06, hspace=0.46)

    ax = fig.add_subplot(gs0[0])
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, lw=0.55)
    xb = np.arange(5)
    ax.errorbar(
        xb, point, yerr=[point - lo, hi - point], fmt="o-", color=BLUE,
        ms=4.2, lw=1.4, capsize=2.8, elinewidth=0.9, capthick=0.9, zorder=3,
    )
    for xi, yi in zip(xb, point):
        if xi == 0:
            ax.annotate(f"{yi:.1f}", (xi, hi[xi]), xytext=(0, 2.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.2, color=BLUE, fontweight="bold")
        elif xi == 4:
            ax.annotate(f"{yi:.1f}", (xi, lo[xi]), xytext=(0, -3.0), textcoords="offset points",
                        ha="center", va="top", fontsize=6.2, color=BLUE, fontweight="bold")
        else:
            ax.annotate(f"{yi:.1f}", (xi, yi), xytext=(4.5, 2.0), textcoords="offset points",
                        ha="left", va="bottom", fontsize=6.2, color=BLUE, fontweight="bold")

    ax.set_xticks(xb, [f"{b}\n{nl}" for b, nl in zip(ORDER, n_labels)])
    ax.tick_params(axis="x", top=False, labelsize=6.2)
    ax.text(-0.04, -0.058, "n:", transform=ax.transAxes, ha="right", va="center", fontsize=6.2, color="0.35")
    ax.set_xlabel("Target box covered by\nanother vessel's box (%)", labelpad=4)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(58.5, 92.5)
    ax.set_xlim(-0.55, 4.65)
    ax.yaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))
    plabel(ax, "a", x=-0.03, y=1.02)

    letters = "bcdefg"
    for i, rec in enumerate(examples_records):
        im_full = rec["im_full"]
        im_crop = rec["im_crop"]
        tb, ob = rec["tb"], rec["ob"]

        f = fig.add_subplot(gs[i, 0])
        f.imshow(im_full)
        f.set_xticks([]); f.set_yticks([]); f.set_anchor("W")
        f.add_patch(Rectangle((ob[0], ob[1]), ob[2] - ob[0], ob[3] - ob[1], fill=False, ec=OTH, lw=1.15))
        f.add_patch(Rectangle((tb[0], tb[1]), tb[2] - tb[0], tb[3] - tb[1], fill=False, ec=TGT, lw=1.15, ls=(0, (3, 1.5))))
        for s in f.spines.values():
            s.set_linewidth(0.55)
        f.set_ylabel(f"Frame {rec['img_id']}", fontsize=6.6, labelpad=2.5)
        plabel(f, letters[i], x=-0.04, y=1.03)

        c = fig.add_subplot(gs[i, 1])
        c.imshow(im_crop)
        c.set_xticks([]); c.set_yticks([]); c.set_anchor("W")
        for s in c.spines.values():
            s.set_edgecolor(TGT); s.set_linewidth(1.15)
        c.set_title(f"Crop given to the model (covered {rec['covered_pct']}%)", fontsize=6.6, pad=2.5, loc="left")
        c.text(
            0.0, -0.07,
            f"Label: {rec['label']}\nAnswer: {rec['answer']}  ·  other vessel: {rec['other_class']}",
            transform=c.transAxes, fontsize=6.4, va="top", ha="left", linespacing=1.25,
        )

    h1 = Rectangle((0, 0), 1, 1, fill=False, ec=TGT, lw=1.2, ls=(0, (3, 1.5)))
    h2 = Rectangle((0, 0), 1, 1, fill=False, ec=OTH, lw=1.2)
    fig.legend(
        [h1, h2], ["Target vessel's box", "Other vessel's box"],
        loc="lower center", ncol=2, bbox_to_anchor=(0.64, -0.055), frameon=False, fontsize=7.0,
    )
    save(fig, out, "fig7_overlap")


# ------------------------------------------------------------------ fig8_risk_coverage (single column)
def fig8_risk_coverage(out: Path, cov_pct, cc, ct, cd):
    """Risk-coverage curves for three selective abstention scores (mean of five block splits)."""
    fig, ax = plt.subplots(figsize=(COL1, 2.65))
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, lw=0.5)

    ax.plot(cov_pct, cd, color=LGREY, lw=1.25, ls="-.", label="Confidence + tier + conditions (AURC 0.071)", zorder=2)
    ax.plot(cov_pct, ct, color=GREY, lw=1.25, ls="--", label="Confidence + tier (AURC 0.061)", zorder=3)
    ax.plot(cov_pct, cc, color=BLUE, lw=1.65, label="Confidence only, FIDES (AURC 0.049)", zorder=4)

    ax.axvline(80, color=INK, lw=0.65, ls=":", zorder=2)
    err80 = float(np.interp(80.0, cov_pct, cc))
    ax.plot(80.0, err80, "o", color=BLUE, ms=4.4, mec="white", mew=0.6, zorder=5)
    ax.annotate(
        f"80% coverage:\n{err80:.1f}% error (90.4% acc.)",
        xy=(79.5, err80), xytext=(51.5, 11.4),
        fontsize=6.1, ha="center", va="center", color=BLUE, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", lw=0.65, color=BLUE, mutation_scale=6),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#C5D5E4", lw=0.5),
        zorder=6,
    )

    ax.set_xlabel("Coverage (%)")
    ax.set_ylabel("Error rate among answered (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 20)
    ax.minorticks_on()
    ax.legend(loc="upper left", borderaxespad=0.55, fontsize=6.0)

    save(fig, out, "fig8_risk_coverage")


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-crop", type=Path, default=None, help="Raw per-crop CSV (optional if cached CSVs exist)")
    p.add_argument("--logit-lens", type=Path, default=here / "fig4_logit_lens.csv")
    p.add_argument("--frames", type=Path, default=None, help="SeaShips frames/XML directory (optional if frames_cache exists)")
    p.add_argument("--examples", type=Path, default=here / "examples_fig7_cached.csv")
    p.add_argument("--extra", type=Path, default=None, help="Seed-0 evidence_per_crop_extra.csv for the worked examples (optional)")
    p.add_argument("--ann", type=Path, default=here / "worked_examples_ann.csv")
    p.add_argument("--worked-cues", type=Path, default=here / "worked_examples_cues.csv")
    p.add_argument("--cache", type=Path, default=here / "frames_cache")
    p.add_argument("--out", type=Path, default=here / "figures")
    a = p.parse_args()

    # figures without image panels
    fig1_leakage(a.out)
    fig2_architecture(a.out)
    fig4_summary(a.out)
    fig5_logit_lens(a.out, a.logit_lens)
    fig6_dial(a.out)

    # Helper to load worked-example crop either from raw frames or frames_cache
    def load_crop(cid: str):
        if a.frames:
            img_id, box_i = cid.split("_")
            _, tb = voc_boxes(a.frames / f"{img_id}.xml")[int(box_i)]
            im = Image.open(a.frames / f"{img_id}.jpg")
            pw, ph = CROP_PAD * (tb[2] - tb[0]), CROP_PAD * (tb[3] - tb[1])
            cb = (max(0, round(tb[0] - pw)), max(0, round(tb[1] - ph)),
                  min(im.width, round(tb[2] + pw)), min(im.height, round(tb[3] + ph)))
            return im.crop(cb)
        return Image.open(a.cache / f"crop_{cid}.png")

    ann_df = pd.read_csv(a.ann, dtype={"crop_id": str})
    if a.per_crop and a.extra:
        pc_cues = pd.read_csv(a.per_crop, dtype={"crop_id": str})
        ex_df = pd.read_csv(a.extra, dtype={"crop_id": str})
        cues_df = pc_cues.merge(ex_df[["crop_id", "confidence", "tti_answer"]], on="crop_id", how="inner")
    else:
        cues_df = pd.read_csv(a.worked_cues, dtype={"crop_id": str})

    # worked example and failure examples
    fig3_worked_example(a.out, cues_df, ann_df, load_crop("003863_0"), crop_id="003863_0")
    fig9_failures(a.out, cues_df, ann_df, load_crop("004075_0"), load_crop("006437_0"),
                  cid_recovered="004075_0", cid_unrecovered="006437_0")

    # overlap and risk-coverage
    if a.per_crop and a.frames:
        pc = pd.read_csv(a.per_crop)
        bins_data = overlap_bins(pc)
        ex = pd.read_csv(a.examples, dtype={"img_id": str})
        recs = []
        for _, r in ex.iterrows():
            img = str(r.img_id).zfill(6)
            objs = voc_boxes(a.frames / f"{img}.xml")
            (tlab, tb), (olab, ob) = objs[int(r.target_box_index)], objs[int(r.covering_box_index)]
            sel = pc[(pc.img_id.astype(str).str.zfill(6) == img)
                     & (pc.crop_id.astype(str).str.endswith(f"_{int(r.target_box_index)}"))
                     & (pc.seed == 0)]
            ans = sel.answer.iloc[0] if len(sel) else "?"
            cov = int(round(sel.covered_share.iloc[0] * 100)) if len(sel) else 0
            im = Image.open(a.frames / f"{img}.jpg")
            pw, ph = CROP_PAD * (tb[2] - tb[0]), CROP_PAD * (tb[3] - tb[1])
            cb = (max(0, round(tb[0] - pw)), max(0, round(tb[1] - ph)),
                  min(im.width, round(tb[2] + pw)), min(im.height, round(tb[3] + ph)))
            recs.append(dict(img_id=img, im_full=im, im_crop=im.crop(cb), tb=tb, ob=ob,
                             label=tlab, answer=ans, other_class=olab, covered_pct=cov))
        fig7_overlap(a.out, bins_data, recs)

        grid = np.linspace(0.05, 1.0, 96)
        def curve(col):
            rs = []
            for _, g in pc.groupby("seed"):
                o = np.argsort(-g[col].to_numpy(), kind="mergesort")
                err = 1 - g.correct.to_numpy()[o]
                k = np.arange(1, len(o) + 1)
                rs.append(np.interp(grid, k / len(o), np.cumsum(err) / k))
            return np.mean(rs, axis=0) * 100.0
        fig8_risk_coverage(a.out, grid * 100.0, curve("confidence"),
                           curve("score_conf_tier"), curve("score_conf_tier_conditions"))
    else:
        ov = pd.read_csv(here / "fig7_overlap_bins.csv")
        bins_data = (ov.point.to_numpy(), ov.lo.to_numpy(), ov.hi.to_numpy(), ov.n_label.tolist())
        ex = pd.read_csv(a.examples, dtype={"img_id": str})
        recs = []
        for _, r in ex.iterrows():
            img = str(r.img_id).zfill(6)
            recs.append(dict(
                img_id=img,
                im_full=Image.open(a.cache / f"frame_{img}.png"),
                im_crop=Image.open(a.cache / f"crop_{img}.png"),
                tb=(r.tgt_px0, r.tgt_py0, r.tgt_px1, r.tgt_py1),
                ob=(r.oth_px0, r.oth_py0, r.oth_px1, r.oth_py1),
                label=r.label, answer=r.answer, other_class=r.other_class,
                covered_pct=int(r.covered_pct),
            ))
        fig7_overlap(a.out, bins_data, recs)

        rc = pd.read_csv(here / "fig8_risk_coverage.csv")
        fig8_risk_coverage(a.out, rc.coverage_pct.to_numpy(), rc.err_confidence.to_numpy(),
                           rc.err_conf_tier.to_numpy(), rc.err_conf_tier_cond.to_numpy())


if __name__ == "__main__":
    main()

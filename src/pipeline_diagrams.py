"""
MRI Course - Final Project (361.2.6501)
Brain Tumor Segmentation

Or Berebi      - 204327886
Yhonatan Gayer - 316389592

The two pipeline diagrams the report asks for (sections 5.4 and 5.5): plain
boxes and arrows, no colour, sized to be read at ~16 cm wide on a LaTeX page.

    python pipeline_diagrams.py                 # -> results_final/pipeline_*.png

Box outline says where a setting comes from:
    solid       fixed by us, nothing is fitted
    dashed      hyper-parameters calibrated on the TRAIN split
    dash-dot    setting chosen on the VALIDATION split
Test is never used to choose anything - that is the point of the encoding.
"""

import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import figstyle
import results_layout

OUT_DIR = pathlib.Path("results_final")

# Drawn for \includegraphics[width=0.85\linewidth], via the same helper every other
# figure uses instead of re-deriving the text width here.
FIG_W = figstyle.width(0.85)

# The boxes are laid out on a fixed 0-100 grid but the text in them is sized in
# points, so the canvas height is what decides whether the two fit. It used to be
# hardcoded at 3.4-3.5 in, which put 100 grid units into 245 pt: a box 5.4 units
# tall was 13 pt and had to hold a 9 pt bold line above a 7.6 pt one. Every box in
# both diagrams overlapped its own caption, and the title landed on the first box.
#
# So the height is derived from the grid instead. One y unit is worth PT_PER_UNIT
# points, which makes a 5.4-unit box 21.6 pt - enough for 9 pt over 7.6 pt with
# room to spare. Raise this if a step is ever added with a taller caption.
PT_PER_UNIT = 4.0
FIG_H = 100 * PT_PER_UNIT / 72.0

# how a box outline encodes where its settings were chosen
STYLE = {
    "fixed": dict(linestyle="solid", linewidth=1.0),
    "train": dict(linestyle=(0, (5, 2)), linewidth=1.3),
    "val": dict(linestyle=(0, (6, 2, 1, 2)), linewidth=1.3),
    "io": dict(linestyle="solid", linewidth=1.8),
}

FS_TITLE = 10.0
FS_MAIN = 9.0
FS_DETAIL = 7.6
FS_NOTE = 7.6


def box(ax, cx, cy, w, h, main, detail=None, kind="fixed"):
    """One rounded box centred on (cx, cy), with an optional smaller second line."""
    patch = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.35,rounding_size=1.2",
        facecolor="white", edgecolor="black", **STYLE[kind])
    ax.add_patch(patch)

    if detail:
        ax.text(cx, cy + h * 0.17, main, ha="center", va="center",
                fontsize=FS_MAIN, fontweight="bold")
        ax.text(cx, cy - h * 0.26, detail, ha="center", va="center",
                fontsize=FS_DETAIL)
    else:
        ax.text(cx, cy, main, ha="center", va="center",
                fontsize=FS_MAIN, fontweight="bold")
    return cy - h / 2, cy + h / 2


def arrow(ax, cx, y_from, y_to):
    """A short vertical arrow between two stacked boxes."""
    ax.add_patch(FancyArrowPatch(
        (cx, y_from), (cx, y_to),
        arrowstyle="-|>", mutation_scale=11,
        linewidth=1.0, color="black", shrinkA=0, shrinkB=0))


def bracket(ax, x, y_top, y_bottom, label):
    """A right-hand brace spanning several boxes, with a rotated label."""
    tick = 1.2
    ax.plot([x, x], [y_bottom, y_top], color="black", linewidth=0.8)
    ax.plot([x - tick, x], [y_top, y_top], color="black", linewidth=0.8)
    ax.plot([x - tick, x], [y_bottom, y_bottom], color="black", linewidth=0.8)
    ax.text(x + 1.0, (y_top + y_bottom) / 2, label, ha="center", va="center",
            fontsize=FS_NOTE, rotation=270, style="italic")


def legend(ax, y):
    """The outline encoding, spelled out in one row under the diagram."""
    entries = [("fixed", "fixed, nothing fitted"),
               ("train", "calibrated on TRAIN"),
               ("val", "chosen on VALIDATION")]
    x = 4.0
    for kind, text in entries:
        ax.add_patch(FancyBboxPatch(
            (x, y - 0.9), 4.4, 1.8,
            boxstyle="round,pad=0.15,rounding_size=0.5",
            facecolor="white", edgecolor="black", **STYLE[kind]))
        ax.text(x + 5.6, y, text, ha="left", va="center", fontsize=FS_NOTE)
        x += 33.0


def new_canvas(title):
    """
    A canvas whose axes fills the figure exactly, so 1 y unit is PT_PER_UNIT points.

    layout="none" and the full-bleed add_axes are both load-bearing: any layout
    engine would shrink the axes inside the figure, and the grid-to-points mapping
    the box sizes depend on would silently stop holding.
    """
    figstyle.apply()
    fig = plt.figure(figsize=(FIG_W, FIG_H), layout="none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(50, 98.5, title, ha="center", va="top",
            fontsize=FS_TITLE, fontweight="bold")
    return fig, ax


def draw_stack(ax, steps, cx=44, width=68, top=94.5, height=5.4, gap=1.6):
    """
    Stack the steps top to bottom, joined by arrows.

    Returns the (top, bottom) y of every box so brackets can span a range.
    """
    spans = []
    y = top
    for i, (main, detail, kind) in enumerate(steps):
        cy = y - height / 2
        bottom, top_edge = box(ax, cx, cy, width, height, main, detail, kind)
        spans.append((top_edge, bottom))
        y = bottom - gap
        if i < len(steps) - 1:
            arrow(ax, cx, bottom, y)
    return spans


def baseline_diagram(out_path):
    steps = [
        ("4 MRI modalities, one slice",
         "240 x 240 x 4   [FLAIR, T1, T1ce, T2]", "io"),
        ("brain mask",
         "background is a constant negative value, not zero", "fixed"),
        ("clip to [1, 99] percentiles",
         "per modality, inside the brain mask", "fixed"),
        ("z-score per modality",
         "mean and std taken inside the brain mask only", "fixed"),
        ("add contrast channels",
         "FLAIR - T1  and  T2 - FLAIR   ->  6 channels", "fixed"),
        ("candidate mask",
         "keep FLAIR >= p50, suppress CSF (bright T2, dark FLAIR)", "val"),
        ("per-slice Gaussian Mixture Model",
         "K = 4, full covariance, 6 features per pixel, refitted per slice", "train"),
        ("rank components, pick the tumor",
         "by mean FLAIR / T2 brightness; top 2 components = tumor", "train"),
        ("morphological clean-up",
         "open r=1, close r=2, fill holes, drop objects < 150 px", "train"),
        ("clamp to the brain mask",
         "nothing outside the head can be called tumor", "fixed"),
        ("binary whole-tumor mask",
         "240 x 240, tumor vs background", "io"),
    ]
    fig, ax = new_canvas("Baseline pipeline - classical GMM segmentation")
    spans = draw_stack(ax, steps)

    bracket(ax, 80, spans[1][0], spans[5][1], "pre-processing")
    bracket(ax, 80, spans[6][0], spans[8][1], "GMMTumorSegmenter")
    ax.text(50, 16.0,
            "Unsupervised: the GMM is refitted on every slice and never sees a label. fit() only\n"
            "calibrates K, how many components count as tumor, the ranking rule and min_area,\n"
            "all on the training split. The test split is used once, at the very end.",
            ha="center", va="top", fontsize=FS_NOTE, style="italic")
    legend(ax, 5.5)

    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


def unet_diagram(out_path):
    steps = [
        ("BraTS 2020 - 369 volumes",
         "central slices 60-100; split by VOLUME 60 / 15 / 25 (train / val / test)", "io"),
        ("4 MRI modalities, one slice",
         "240 x 240 x 4   [FLAIR, T1, T1ce, T2]", "io"),
        ("brain mask",
         "background is a constant negative value, not zero", "fixed"),
        ("clip to [1, 99] percentiles",
         "per modality, inside the brain mask", "fixed"),
        ("z-score per modality",
         "no candidate mask - the network sees the whole brain", "fixed"),
        ("augmentation  (training split only)",
         "horizontal / vertical flips, 90 degree rotations", "fixed"),
        # One line, not two: a box holds one caption line: see PT_PER_UNIT.
        ("U-Net  (~7.8 M parameters)",
         "depth 4, 32-64-128-256, 512 bottleneck, skips, 1 logit", "train"),
        ("sigmoid",
         "logit -> per-pixel tumor probability", "fixed"),
        ("threshold at 0.35",
         "swept over 0.3 - 0.9 on the validation split", "val"),
        ("binary whole-tumor mask",
         "240 x 240, tumor vs background", "io"),
    ]
    fig, ax = new_canvas("Our model - 2D U-Net segmentation pipeline")
    spans = draw_stack(ax, steps, height=5.4, gap=2.2)

    bracket(ax, 80, spans[2][0], spans[5][1], "pre-processing")
    bracket(ax, 80, spans[6][0], spans[8][1], "UNetTumorSegmenter")
    ax.text(50, 16.0,
            "Loss: 0.5 x BCEWithLogits + 0.5 x soft Dice - the tumor is ~2.6% of a slice, so plain\n"
            "BCE is minimised by predicting all background. AdamW, cosine schedule, early stopping\n"
            "on validation Dice. The test split is used once, by main.py.",
            ha="center", va="top", fontsize=FS_NOTE, style="italic")
    legend(ax, 5.5)

    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description="the two pipeline diagrams")
    parser.add_argument("--out", type=pathlib.Path, default=OUT_DIR)
    args = parser.parse_args()

    results_layout.prepare(args.out)
    baseline_diagram(results_layout.path(args.out, "pipeline_baseline.png"))
    unet_diagram(results_layout.path(args.out, "pipeline_unet.png"))


if __name__ == "__main__":
    main()

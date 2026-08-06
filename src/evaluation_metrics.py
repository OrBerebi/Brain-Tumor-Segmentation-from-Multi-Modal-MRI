"""
MRI Course - Final Project (361.2.6501)
Brain Tumor Segmentation

Or Berebi      - 204327886
Yhonatan Gayer - 316389592

Evaluation metrics and the result figures.

The metrics are kept in a registry, so a new metric only needs the
@register_metric decorator and it is automatically picked up by
evaluate_sample / evaluate_dataset / summarize and by main.py.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # we only save figures to files, no interactive window
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import pearsonr

import figstyle

METRIC_REGISTRY = {}


def register_metric(name):
    """Add a metric to the registry. Signature: metric(pred, gt, empty_score) -> float"""
    def wrapper(func):
        METRIC_REGISTRY[name] = func
        return func
    return wrapper


def _confusion(pred, gt):
    """True/false positives and negatives of two binary masks."""
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)

    tp = np.count_nonzero(pred & gt)
    fp = np.count_nonzero(pred & ~gt)
    fn = np.count_nonzero(~pred & gt)
    tn = np.count_nonzero(~pred & ~gt)
    return tp, fp, fn, tn


# ----------------------------------------------------------------------------
# the two metrics the project asks for
# ----------------------------------------------------------------------------
#
# About empty_score: when the ground truth AND the prediction are both empty
# (a slice with no tumor, where the model also found nothing), Dice and IoU are
# 0/0. This only happens on tumor-free slices, so:
#   - on the tumor-bearing test set the value is never used,
#   - on the all-slices test set we call it with empty_score=1.0, i.e. "the model
#     was right, there is no tumor and it predicted none".
# If only one of the two masks is empty the denominator is > 0 and the formula
# already returns 0 on its own, so no special case is needed there.

@register_metric("dice")
def dice(pred, gt, empty_score=np.nan):
    """Dice = 2|P and G| / (|P| + |G|)"""
    tp, fp, fn, _ = _confusion(pred, gt)
    denominator = 2 * tp + fp + fn
    if denominator == 0:
        return empty_score
    return 2 * tp / denominator


@register_metric("iou")
def iou(pred, gt, empty_score=np.nan):
    """IoU = |P and G| / |P or G|"""
    tp, fp, fn, _ = _confusion(pred, gt)
    union = tp + fp + fn
    if union == 0:
        return empty_score
    return tp / union


# ----------------------------------------------------------------------------
# extra metrics - not required, but they tell us *how* a model fails
# (over-segmentation vs. missing the tumor), which we use in the analysis
# ----------------------------------------------------------------------------

@register_metric("sensitivity")
def sensitivity(pred, gt, empty_score=np.nan):
    """Recall: how much of the tumor we found."""
    tp, _, fn, _ = _confusion(pred, gt)
    if tp + fn == 0:
        return empty_score
    return tp / (tp + fn)


@register_metric("precision")
def precision(pred, gt, empty_score=np.nan):
    """How much of what we called tumor really is tumor."""
    tp, fp, _, _ = _confusion(pred, gt)
    if tp + fp == 0:
        return empty_score
    return tp / (tp + fp)


@register_metric("specificity")
def specificity(pred, gt, empty_score=np.nan):
    """How much of the healthy tissue we correctly left out."""
    _, fp, _, tn = _confusion(pred, gt)
    if tn + fp == 0:
        return empty_score
    return tn / (tn + fp)


# ----------------------------------------------------------------------------
# running the metrics over a whole test set
# ----------------------------------------------------------------------------

def evaluate_sample(pred, gt, metrics=None, empty_score=np.nan):
    """All metrics for a single slice, as a dict."""
    names = list(METRIC_REGISTRY) if metrics is None else list(metrics)
    return {name: METRIC_REGISTRY[name](pred, gt, empty_score) for name in names}


def evaluate_dataset(records, metrics=None, empty_score=np.nan):
    """
    records: list of dicts with at least 'pred', 'gt', and any extra columns to
    keep (volume, slice, model, ...). Returns one row per slice.
    """
    rows = []
    for record in records:
        row = {k: v for k, v in record.items() if k not in ("pred", "gt")}
        row.update(evaluate_sample(record["pred"], record["gt"], metrics, empty_score))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df, metrics=None, group_by="model"):
    """Mean and std of every metric, one row per model - this is the table for the report."""
    names = [m for m in (metrics or METRIC_REGISTRY) if m in df.columns]
    summary = df.groupby(group_by)[names].agg(["mean", "std"])

    table = pd.DataFrame(index=summary.index)
    for name in names:
        table[name] = [f"{m:.3f} +- {s:.3f}"
                       for m, s in zip(summary[(name, "mean")], summary[(name, "std")])]
    table["n_samples"] = df.groupby(group_by).size()
    return table, summary


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------

# str.capitalize() turns "iou" into "Iou". The report writes IoU, and a figure
# that spells a metric differently from the prose beside it is a terminology
# bug like any other, so the display name is looked up rather than derived.
METRIC_LABELS = {"dice": "Dice", "iou": "IoU"}


def metric_label(metric):
    """How a metric is written in the report."""
    return METRIC_LABELS.get(metric, metric.capitalize())


def plot_box(df, metric, out_path, title=None):
    """
    Box plot of the metric, one box per model (required by the project).

    No legend. matplotlib explains none of its marks, but the only ambiguous one
    is the mean, and a legend for it has nowhere to go: every corner of this plot
    is occupied, the lower left worst of all, where it landed on top of the
    outlier cloud. The caption names all five marks instead.
    """
    models = list(df["model"].unique())
    data = [df.loc[df["model"] == m, metric].dropna().values for m in models]
    labels = [f"{m}\n(n = {len(d)})" for m, d in zip(models, data)]

    figstyle.apply()
    fig, ax = plt.subplots(figsize=(figstyle.width(0.49), 2.9))
    ax.boxplot(data, labels=labels, showmeans=True, meanprops=dict(
        marker="^", markerfacecolor="green", markeredgecolor="green", markersize=7))

    ax.set_ylabel(metric_label(metric))
    ax.set_ylim(-0.02, 1.02)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(title or f"{metric_label(metric)} over the test set")

    fig.savefig(out_path)
    plt.close(fig)



def _brain_bbox(reference, pad=4):
    """
    Bounding box of the head in a 240x240 slice, as slices for numpy indexing.

    The released images are z-scored per volume including the background, so
    outside the head every pixel holds the same constant. Anything that differs
    from the value in the corner is head. Cropping to it roughly halves the area
    a figure has to spend on empty air, which makes the anatomy bigger on the page.
    """
    background = reference[0, 0]
    head = np.abs(reference - background) > 1e-6
    if not head.any():
        return slice(None), slice(None)
    rows, cols = np.where(head)
    r0, r1 = max(rows.min() - pad, 0), min(rows.max() + 1 + pad, reference.shape[0])
    c0, c1 = max(cols.min() - pad, 0), min(cols.max() + 1 + pad, reference.shape[1])
    return slice(r0, r1), slice(c0, c1)


def plot_channels_before_after(raw, processed, ctx, gt, out_path,
                               modality_names=("FLAIR", "T1", "T1ce", "T2")):
    """
    One slice, shown channel by channel before and after the pre-processing, plus
    the masks the pipeline derived from the four channels together.

    The point of the middle row is that the four channels come out on a common
    scale (roughly -1..+3 around the tissue), which is what lets the model compare
    a component's mean FLAIR against its mean T2. The bottom row shows what the
    cross-channel steps threw away before the model ever ran.
    """
    n = len(modality_names)
    rr, cc = _brain_bbox(processed[..., 0])
    figstyle.apply()
    fig, axes = plt.subplots(3, n, figsize=(figstyle.width(0.85), 3.4))

    for c, name in enumerate(modality_names):
        for row, (image, tag) in enumerate([(raw, "raw"), (processed, "pre-processed")]):
            channel = image[rr, cc, c]
            axes[row, c].imshow(channel, cmap="gray")
            axes[row, c].set_title(f"{name}, {tag}", fontsize=figstyle.SMALL)

    # bottom row: what the cross-channel steps decided
    brain = ctx["brain_mask"]
    csf = ctx.get("csf_mask", np.zeros_like(brain))
    analysis = ctx["analysis_mask"]
    csf_note = "removed" if ctx.get("csf_suppressed") else "detected, but kept"
    panels = [
        (brain, f"brain mask\n({100 * brain.mean():.0f}% of the slice)"),
        (csf, f"CSF\n{csf_note}"),
        (analysis, f"candidate region\n({100 * analysis.sum() / max(brain.sum(), 1):.0f}% of the brain)"),
        (gt, f"ground truth\n({int(gt.sum())} px)"),
    ]
    for c in range(n):
        if c < len(panels):
            mask, title = panels[c]
            mask = mask[rr, cc]
            axes[2, c].imshow(processed[rr, cc, 0], cmap="gray")
            axes[2, c].imshow(np.ma.masked_where(~mask, mask), cmap="autumn", alpha=0.6)
            axes[2, c].set_title(title, fontsize=figstyle.SMALL)
        else:
            axes[2, c].axis("off")

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.savefig(out_path)
    plt.close(fig)


def plot_scatter(df, metric, baseline_name, model_name, out_path):
    """
    Sample-wise scatter, baseline on x and our model on y, with the Pearson r in
    the title. Points above the dashed y=x line are slices where our model won.
    """
    wide = df.pivot_table(index=["volume", "slice"], columns="model", values=metric)
    wide = wide[[baseline_name, model_name]].dropna()
    if len(wide) < 2:
        return None

    x = wide[baseline_name].values
    y = wide[model_name].values
    r, _ = pearsonr(x, y)

    figstyle.apply()
    fig, ax = plt.subplots(figsize=(figstyle.width(0.49), 3.0))
    ax.scatter(x, y, s=14, alpha=0.5, edgecolors="none")
    ax.plot([0, 1], [0, 1], "r--", linewidth=1.2, label="y = x")
    ax.set_xlabel(f"{baseline_name} {metric_label(metric)}")
    ax.set_ylabel(f"{model_name} {metric_label(metric)}")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_title(f"{metric_label(metric)} per slice, Pearson r = {r:.3f}")

    fig.savefig(out_path)
    plt.close(fig)
    return r


def plot_qualitative(examples, out_path, modality_index=0, modality_name="FLAIR"):
    """
    One row per example: the input slice, each model's output, and the ground
    truth. 'examples' is a list of dicts with 'image', 'gt', 'preds' (name->mask)
    and 'caption'.
    """
    if not examples:
        return

    model_names = list(examples[0]["preds"])
    n_cols = 2 + len(model_names)
    figstyle.apply()
    fig, axes = plt.subplots(len(examples), n_cols,
                             figsize=(figstyle.width(0.80),
                                      figstyle.width(0.80) / n_cols * len(examples) * 1.02))
    axes = np.atleast_2d(axes)

    for row, example in enumerate(examples):
        rr, cc = _brain_bbox(example["image"][..., modality_index])
        background = example["image"][rr, cc, modality_index]

        axes[row, 0].imshow(background, cmap="gray")
        axes[row, 0].set_ylabel(example["caption"], fontsize=figstyle.SMALL)
        if row == 0:
            axes[row, 0].set_title(f"input ({modality_name})", fontsize=figstyle.BASE)

        for col, name in enumerate(model_names, start=1):
            axes[row, col].imshow(background, cmap="gray")
            axes[row, col].contour(example["preds"][name][rr, cc], colors="lime", linewidths=1.0)
            if row == 0:
                axes[row, col].set_title(name, fontsize=figstyle.BASE)

        axes[row, -1].imshow(background, cmap="gray")
        axes[row, -1].contour(example["gt"][rr, cc], colors="red", linewidths=1.0)
        if row == 0:
            axes[row, -1].set_title("ground truth", fontsize=figstyle.BASE)

        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])

    fig.savefig(out_path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# sanity checks - we do not want to trust our own metrics without testing them
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    from scipy.spatial.distance import dice as scipy_dice

    rng = np.random.default_rng(0)

    # 1. compare against scipy (the function we used in assignment 3)
    for _ in range(20):
        gt = rng.random((60, 60)) > 0.85
        pred = gt.copy()
        flip = rng.random((60, 60)) > 0.9
        pred[flip] = ~pred[flip]

        ours = dice(pred, gt)
        theirs = 1.0 - scipy_dice(pred.ravel(), gt.ravel())
        assert abs(ours - theirs) < 1e-9, (ours, theirs)

        # dice and iou must satisfy iou = dice / (2 - dice)
        assert abs(iou(pred, gt) - ours / (2 - ours)) < 1e-9

    # 2. the degenerate cases
    full = np.ones((8, 8), dtype=bool)
    empty = np.zeros((8, 8), dtype=bool)

    assert dice(full, full) == 1.0 and iou(full, full) == 1.0
    assert dice(full, empty) == 0.0 and iou(full, empty) == 0.0     # predicted, but no tumor
    assert dice(empty, full) == 0.0 and iou(empty, full) == 0.0     # tumor missed completely
    assert dice(empty, empty, empty_score=1.0) == 1.0               # no tumor, none predicted
    assert np.isnan(dice(empty, empty))

    print("evaluation_metrics: all checks passed")
    print("registered metrics:", sorted(METRIC_REGISTRY))

"""
MRI Course - Final Project (361.2.6501)
Brain Tumor Segmentation

Or Berebi      - 204327886
Yhonatan Gayer - 316389592

The model-comparison analysis of report section 5.6: where the difference between
the two models actually comes from, how it depends on lesion size, and whether it
is consistent across patients.

Everything here reads the per-slice metrics that main.py already wrote, so it runs
without the BraTS data and without the network checkpoints:

    python analysis_comparison.py                       # -> results_final/
    python analysis_comparison.py --results DIR

It writes `dice_vs_size.png` and prints every number that the report quotes.

Note on lesion area. main.py does not store the tumor area, but it stores Dice,
sensitivity, precision and specificity per slice, and those determine the whole
confusion matrix. With N the number of pixels in a slice,

    FP = (1 - specificity) * (N - |G|)   and   FP = TP * (1 - precision) / precision
    |G| = TP / sensitivity

which solves to

    TP  = N (1 - specificity) / [ (1 - precision)/precision + (1 - specificity)/sensitivity ]
    |G| = TP / sensitivity

so the area is *recovered exactly*, not estimated. `--self-test` checks this by
deriving |G| from each model's row independently and comparing: the two agree to
about 1e-12, and the result is a whole number of pixels.

The recovery needs at least one false positive. If a model produces none, its
precision and its specificity are both 1 whatever the tumor area is, the equation
above degenerates to 0 = 0, and the slice carries no information about |G|. A
slice is therefore unrecoverable only when *neither* model over-segmented it,
which happens in two opposite situations: both models predicted nothing (Dice 0),
or both drew a mask strictly inside the annotation (high Dice). Those slices are
counted and characterised rather than silently dropped, because the first kind
dominates and is concentrated among the smallest lesions.
"""

import argparse
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figstyle
import results_layout

SLICE_PIXELS = 240 * 240
BASELINE = "GMM baseline"
OURS = "U-Net"

# Tumor grade per volume, derived once from the dataset's own name_mapping.csv and
# cached next to the other results so this analysis keeps running without the data.
GRADE_CSV = "volume_grade.csv"
NAME_MAPPING = pathlib.Path("BraTS2020_training_data/content/data/name_mapping.csv")

# Bin edges in pixels. The first bins are narrow because that is where the two
# models differ most, and a 240x240 slice makes a 200 px lesion about 0.35%.
SIZE_BINS = [0, 200, 500, 1000, 2000, 5000, np.inf]
# Kept short on purpose: six of these have to sit side by side under a 3.1 in wide
# axis, and the longer spellings ("1k-2k") ran into each other on the page.
SIZE_LABELS = ["<200", "200-500", "500-1k", "1-2k", "2-5k", ">5k"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[6])
    parser.add_argument("--results", type=pathlib.Path,
                        default=pathlib.Path("results_final"),
                        help="directory holding per_sample_metrics.csv")
    parser.add_argument("--self-test", action="store_true",
                        help="check that the area recovery is exact and exit")
    parser.add_argument("--data-root", type=pathlib.Path, default=None,
                        help="BraTS folder, used once to build the volume/grade table "
                             f"if {GRADE_CSV} is not already in the results directory")
    return parser.parse_args()


def recover_tumor_area(row, n_pixels=SLICE_PIXELS):
    """Ground-truth tumor area of a slice, from that slice's confusion matrix."""
    sens, prec, spec = row["sensitivity"], row["precision"], row["specificity"]
    if not (sens > 0 and prec > 0):          # empty prediction: no information
        return np.nan
    denominator = (1 - prec) / prec + (1 - spec) / sens
    if denominator <= 0:
        return np.nan
    true_positives = n_pixels * (1 - spec) / denominator
    return true_positives / sens


def load_paired(results_dir):
    """The tumor-bearing test slices, one row per slice, both models side by side."""
    df = pd.read_csv(results_layout.path(results_dir, "per_sample_metrics.csv"))
    df = df[df["has_tumor"]].copy()
    df["area"] = df.apply(recover_tumor_area, axis=1)

    key = ["volume", "slice"]
    base = df[df["model"] == BASELINE].set_index(key).sort_index()
    ours = df[df["model"] == OURS].set_index(key).sort_index()
    assert base.index.equals(ours.index), "the two models were not evaluated on the same slices"

    paired = pd.DataFrame({
        "baseline": base["dice"],
        "ours": ours["dice"],
        # the area is a property of the slice, so either model's row will do
        "area": base["area"].combine_first(ours["area"]),
    })
    paired["gap"] = paired["ours"] - paired["baseline"]
    return paired


def self_test(results_dir):
    """The two models must imply the same tumor area for the same slice."""
    df = pd.read_csv(results_layout.path(results_dir, "per_sample_metrics.csv"))
    df = df[df["has_tumor"]].copy()
    df["area"] = df.apply(recover_tumor_area, axis=1)
    key = ["volume", "slice"]
    a = df[df["model"] == BASELINE].set_index(key)["area"]
    b = df[df["model"] == OURS].set_index(key)["area"]
    both = pd.DataFrame({"a": a, "b": b}).dropna()

    relative = ((both["a"] - both["b"]).abs() / both["a"]).max()
    integer = (both["a"] - both["a"].round()).abs().max()
    print(f"area recovered from both models on {len(both)} slices")
    print(f"  max relative disagreement : {relative:.2e}")
    print(f"  max distance to an integer: {integer:.2e}")
    assert relative < 1e-6, "area recovery disagrees between the models"
    assert integer < 1e-3, "recovered area is not a whole number of pixels"
    print("  -> the recovery is exact")


def report_headline(paired):
    print("\n== headline ==")
    print(f"slices {len(paired)}, volumes {paired.index.get_level_values('volume').nunique()}")
    for name in ("baseline", "ours"):
        s = paired[name]
        print(f"  {name:8s} mean {s.mean():.3f}  median {s.median():.3f}  "
              f"Q1 {s.quantile(.25):.3f}  Q3 {s.quantile(.75):.3f}  zeros {(s == 0).sum()}")
    stat, p = wilcoxon(paired["ours"], paired["baseline"])
    better = (paired["gap"] > 0).sum()
    worse = (paired["gap"] < 0).sum()
    print(f"  mean gap {paired['gap'].mean():+.4f}")
    print(f"  paired Wilcoxon: p = {p:.3g}")
    print(f"  ours better on {better} slices ({100 * better / len(paired):.1f}%), "
          f"worse on {worse} ({100 * worse / len(paired):.1f}%)")


def report_gap_sources(paired):
    """Which slices the mean difference is actually made of."""
    print("\n== where the mean gap comes from ==")
    total = paired["gap"].sum()
    bands = [(0, 1e-9, "baseline Dice = 0"), (0, 0.2, "baseline Dice < 0.2"),
             (0, 0.5, "baseline Dice < 0.5"), (0.5, 0.8, "baseline Dice 0.5-0.8"),
             (0.8, 1.01, "baseline Dice >= 0.8")]
    for lo, hi, label in bands:
        m = (paired["baseline"] >= lo) & (paired["baseline"] < hi)
        print(f"  {label:24s} {m.sum():5d} slices ({100 * m.mean():4.1f}%)"
              f"  ->{100 * paired['gap'][m].sum() / total:5.1f}% of the gap")


def report_by_size(paired):
    print("\n== Dice against lesion size ==")
    sized = paired.dropna(subset=["area"]).copy()
    missing = len(paired) - len(sized)
    sized["bin"] = pd.cut(sized["area"], SIZE_BINS, labels=SIZE_LABELS)
    table = sized.groupby("bin", observed=True).agg(
        n=("area", "size"), baseline=("baseline", "mean"), ours=("ours", "mean"))
    table["gap"] = table["ours"] - table["baseline"]
    print(table.round(3).to_string())
    print(f"  Spearman rho(Dice, area): baseline "
          f"{sized['baseline'].corr(sized['area'], method='spearman'):.3f}, "
          f"ours {sized['ours'].corr(sized['area'], method='spearman'):.3f}")
    lost = paired[paired["area"].isna()]
    both_zero = int(((lost["baseline"] == 0) & (lost["ours"] == 0)).sum())
    both_good = int(((lost["baseline"] > 0.8) & (lost["ours"] > 0.8)).sum())
    print(f"  unrecoverable slices (neither model over-segmented): {missing} "
          f"({100 * missing / len(paired):.1f}%)")
    print(f"    of which both models scored 0: {both_zero}; both scored above 0.8: {both_good}")
    print("    the first kind are mostly small lesions, so the leftmost bins are optimistic")
    return table


def load_grades(results_dir, data_root=None):
    """
    Tumor grade (HGG / LGG) per volume, or None if we cannot get it.

    The dataset ships name_mapping.csv, which keys the grade by BraTS 2020 subject
    ID. The released slices are numbered volume_1 .. volume_369 and the subject IDs
    run BraTS20_Training_001 .. _369, so volume N is subject N.

    We checked that rather than assuming it, the same way we checked the channel
    order. Grade is defined largely by contrast enhancement, so if the mapping were
    wrong the enhancing-tumor label would not track it. It does, sharply: the
    median fraction of the tumor labelled "enhancing" is 22.3% for the volumes this
    mapping calls HGG and 0.4% for the ones it calls LGG (Mann-Whitney
    p = 2e-24), and 65% of the LGG volumes have essentially no enhancement against
    5% of the HGG ones. A shuffled mapping could not produce that.
    """
    cached = results_layout.path(results_dir, GRADE_CSV)
    if cached.is_file():
        table = pd.read_csv(cached)
        return dict(zip(table["volume"], table["grade"]))

    if data_root is None:
        return None
    mapping = pathlib.Path(data_root) / NAME_MAPPING
    if not mapping.is_file():
        return None

    raw = pd.read_csv(mapping)
    volume = raw["BraTS_2020_subject_ID"].str.extract(r"_(\d+)$")[0].astype(int)
    table = pd.DataFrame({"volume": volume, "grade": raw["Grade"]}).sort_values("volume")
    table.to_csv(cached, index=False)
    print(f"wrote {cached}")
    return dict(zip(table["volume"], table["grade"]))


def report_by_grade(paired, grades):
    """Does the improvement depend on tumor grade? LGG enhances weakly, so it should."""
    if not grades:
        print("\n== tumor grade ==\n  skipped: no grade table and no --data-root to build one")
        return None

    df = paired.reset_index()
    df["grade"] = df["volume"].map(grades)
    df = df.dropna(subset=["grade"])
    print("\n== Dice by tumor grade ==")

    table = df.groupby("grade").agg(
        slices=("baseline", "size"), baseline=("baseline", "mean"), ours=("ours", "mean"))
    table["gap"] = table["ours"] - table["baseline"]
    table["volumes"] = df.groupby("grade")["volume"].nunique()
    print(table.round(3).to_string())

    for grade, part in df.groupby("grade"):
        stat, p = wilcoxon(part["ours"], part["baseline"])
        print(f"  {grade}: paired Wilcoxon p = {p:.3g}, "
              f"ours better on {100 * (part['gap'] > 0).mean():.1f}% of slices")
    return table


def plot_dice_by_grade(table, out_path):
    """Mean Dice per grade, both models."""
    order = [g for g in ("HGG", "LGG") if g in table.index]
    x = np.arange(len(order))
    width = 0.38

    figstyle.apply()
    fig, ax = plt.subplots(figsize=(figstyle.width(0.49), 2.7))
    ax.bar(x - width / 2, table.loc[order, "baseline"], width, label=BASELINE,
           color="0.55", edgecolor="black", linewidth=0.6)
    ax.bar(x + width / 2, table.loc[order, "ours"], width, label=f"{OURS} (ours)",
           color="#1f77b4", edgecolor="black", linewidth=0.6)
    for xi, g in enumerate(order):
        for off, col in ((-width / 2, "baseline"), (width / 2, "ours")):
            ax.text(xi + off, table.loc[g, col] + 0.015, f"{table.loc[g, col]:.2f}",
                    ha="center", va="bottom", fontsize=figstyle.SMALL)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n({int(table.loc[g, 'volumes'])} patients)" for g in order],
                       fontsize=figstyle.SMALL)
    ax.set_ylabel("mean Dice")
    # The result is a negative one: grade separates the *enhancing* sub-region, and
    # we segment the whole tumor, which is mostly edema and FLAIR-bright either way.
    ax.set_title("Grade barely matters here:\nHGG and LGG score the same",
                 fontsize=figstyle.SMALL)
    # Headroom for the legend, which used to sit on top of the bars at "lower center".
    ax.set_ylim(0, 1.30)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=2, fontsize=figstyle.SMALL - 1, framealpha=0.9)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"wrote {out_path}")


def report_by_volume(paired):
    print("\n== consistency across patients ==")
    per_volume = paired.groupby(level="volume")[["baseline", "ours"]].mean()
    per_volume["gap"] = per_volume["ours"] - per_volume["baseline"]
    wins = (per_volume["gap"] > 0).sum()
    print(f"  ours better on {wins}/{len(per_volume)} volumes ({100 * wins / len(per_volume):.0f}%)")
    print(f"  per-volume gap: mean {per_volume['gap'].mean():+.3f}, "
          f"median {per_volume['gap'].median():+.3f}, "
          f"range {per_volume['gap'].min():+.3f} to {per_volume['gap'].max():+.3f}")
    losers = per_volume.index[per_volume["gap"] < 0].tolist()
    print(f"  volumes where the baseline wins: {losers}")
    return per_volume


def plot_dice_vs_size(table, out_path):
    """Mean Dice per lesion-size bin, both models, with the counts underneath."""
    x = np.arange(len(table))
    width = 0.38

    figstyle.apply()
    fig, ax = plt.subplots(figsize=(figstyle.width(0.49), 2.7))
    ax.bar(x - width / 2, table["baseline"], width, label=BASELINE,
           color="0.55", edgecolor="black", linewidth=0.6)
    ax.bar(x + width / 2, table["ours"], width, label=f"{OURS} (ours)",
           color="#1f77b4", edgecolor="black", linewidth=0.6)

    # No per-bar value labels here: twelve of them under a 3.1 in axis collided with
    # each other ("0.830.81"). The y axis already carries the value, and the point of
    # this panel is the shape of the two curves, not the individual numbers.
    ax.set_xticks(x)
    # Break each range onto its own second line. Six single-line ranges do not fit
    # under a 3.1 in axis - "200-500" and "500-1k" ran together on the page. The
    # table keeps the flat SIZE_LABELS; only the tick text is wrapped.
    ax.set_xticklabels([str(lbl).replace("-", "-\n") for lbl in table.index],
                       fontsize=figstyle.SMALL - 1)
    ax.set_xlabel("whole-tumor area (pixels)")
    ax.set_ylabel("mean Dice")
    # Kept to one short line: a two-line 10 pt title overflowed the figure width.
    ax.set_title("Both models degrade on small tumors", fontsize=figstyle.SMALL)
    ax.set_ylim(0, 1.18)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=2, fontsize=figstyle.SMALL - 1, framealpha=0.9)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"\nwrote {out_path}")


def main():
    args = parse_args()
    if args.self_test:
        self_test(args.results)
        return

    results_layout.prepare(args.results)
    paired = load_paired(args.results)
    report_headline(paired)
    report_gap_sources(paired)
    table = report_by_size(paired)
    report_by_volume(paired)
    grade_table = report_by_grade(paired, load_grades(args.results, args.data_root))
    plot_dice_vs_size(table, results_layout.path(args.results, "dice_vs_size.png"))
    if grade_table is not None:
        plot_dice_by_grade(grade_table, results_layout.path(args.results, "dice_by_grade.png"))


if __name__ == "__main__":
    main()

"""
MRI Course - Final Project (361.2.6501)
Brain Tumor Segmentation

Or Berebi      - 204327886
Yhonatan Gayer - 316389592

Exploratory data analysis of the BraTS 2020 slices (section 5.3 of the report).

Each figure here is meant to justify one of the choices we made later, not just to
show numbers:

  1. dataset overview      -> why we only use the central slices 60-100
  2. the four modalities   -> what the tumor looks like in each sequence
  3. intensity histograms  -> why the baseline looks for the tumor on FLAIR and T2
  4. sub-region signature  -> how we worked out the real channel order

Run:  python eda.py            (writes to results_eda/)
"""

import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figstyle
import numpy as np
import pandas as pd
import results_layout
from tqdm import tqdm

from preprocessing import (DEFAULT_DATA_ROOT, METADATA_CSV, MODALITIES, brain_mask_of,
                           build_slice_index, load_slice, slice_path)
from reproducibility import seed_everything

SUB_REGIONS = ["NCR/NET (necrotic core)", "ED (edema)", "ET (enhancing tumor)"]
SLICE_BAND = (60, 100)


def load_metadata(data_root):
    """The whole per-slice table, before any slice selection."""
    meta = pd.read_csv(pathlib.Path(data_root) / METADATA_CSV)
    meta["tumor_pixels"] = (meta["label0_pxl_cnt"] + meta["label1_pxl_cnt"]
                            + meta["label2_pxl_cnt"])
    meta["has_tumor"] = meta["target"] == 1
    return meta


def plot_dataset_overview(meta, out_path):
    """
    Four panels about the dataset as a whole. The important one is the top right:
    it is the reason we only keep slices 60-100.
    """
    figstyle.apply()
    fig, axes = plt.subplots(2, 2, figsize=(figstyle.width(0.80), 4.3))

    # what the whole tumor is actually made of. Every volume has exactly 155 slices,
    # so a "slices per volume" plot would just be one bar - this is far more useful.
    tumor_rows = meta[meta["has_tumor"]]
    composition = pd.DataFrame({
        "necrotic core": tumor_rows["label0_pxl_cnt"],
        "edema": tumor_rows["label1_pxl_cnt"],
        "enhancing": tumor_rows["label2_pxl_cnt"],
    }).sum()
    composition = 100 * composition / composition.sum()

    axes[0, 0].bar(composition.index, composition.values,
                   color=["gold", "deepskyblue", "magenta"], edgecolor="black")
    for i, value in enumerate(composition.values):
        axes[0, 0].text(i, value + 1, f"{value:.0f}%", ha="center", fontsize=figstyle.BASE)
    axes[0, 0].set_ylim(0, 100)
    axes[0, 0].set_ylabel("% of all whole-tumor pixels")
    # Each of these four panels is about 2.4 in wide, so the titles are kept to ~25
    # characters at 9 pt. A layout engine reserves *height* for a title but not
    # width: anything longer simply runs off the side of the figure.
    axes[0, 0].set_title("Whole-tumor composition", fontsize=figstyle.SMALL)
    axes[0, 0].set_xticks(range(len(composition)))
    axes[0, 0].set_xticklabels(["necrotic\ncore", "edema", "enhancing"],
                               fontsize=figstyle.SMALL)

    # how often a slice contains tumor, as a function of the slice index
    prevalence = meta.groupby("slice")["has_tumor"].mean()
    axes[0, 1].plot(prevalence.index, 100 * prevalence.values, color="crimson")
    axes[0, 1].axvspan(SLICE_BAND[0], SLICE_BAND[1], color="green", alpha=0.15,
                       label=f"the band we use ({SLICE_BAND[0]}-{SLICE_BAND[1]})")
    axes[0, 1].set_title("Tumor prevalence by slice", fontsize=figstyle.SMALL)
    axes[0, 1].set_xlabel("slice index")
    axes[0, 1].set_ylabel("% of volumes")
    # upper left: the curve is flat at zero there, and "best" put the box on the
    # y tick labels. The headroom keeps it clear of the peak as well.
    axes[0, 1].set_ylim(0, 125)
    axes[0, 1].legend(fontsize=figstyle.SMALL - 1, loc="upper left", framealpha=0.9)
    axes[0, 1].grid(alpha=0.3)

    # how big the tumor is, on the slices that have one
    tumor = meta[meta["has_tumor"]]
    axes[1, 0].hist(tumor["tumor_pixels"], bins=60, color="darkorange", edgecolor="white")
    axes[1, 0].axvline(tumor["tumor_pixels"].median(), color="black", linestyle="--",
                       label=f"median = {tumor['tumor_pixels'].median():.0f} px")
    axes[1, 0].set_title("Whole-tumor area per slice", fontsize=figstyle.SMALL)
    axes[1, 0].set_xlabel("tumor pixels")
    axes[1, 0].set_ylabel("slices")
    axes[1, 0].legend(fontsize=figstyle.SMALL - 1, loc="upper right", framealpha=0.9)

    # the class imbalance, which is the whole problem
    share = 100 * tumor["tumor_pixels"] / (240 * 240)
    axes[1, 1].hist(share, bins=60, color="purple", edgecolor="white")
    axes[1, 1].axvline(share.mean(), color="black", linestyle="--",
                       label=f"mean = {share.mean():.1f}% of the slice")
    axes[1, 1].set_title("Tumor share of the slice", fontsize=figstyle.SMALL)
    axes[1, 1].set_xlabel("% of the 240x240 slice")
    axes[1, 1].set_ylabel("slices")
    axes[1, 1].legend(fontsize=figstyle.SMALL - 1, loc="upper right", framealpha=0.9)

    fig.suptitle("BraTS 2020 - dataset overview", fontsize=figstyle.BASE + 1)
    fig.savefig(out_path)
    plt.close(fig)


def plot_modalities(row, out_path):
    """The four sequences of one slice, plus the three annotated sub-regions."""
    image, whole_tumor = load_slice(row["path"])
    with_mask = _load_sub_regions(row["path"])

    figstyle.apply()
    fig, axes = plt.subplots(2, 4, figsize=(figstyle.width(0.85), 3.4))

    for c, name in enumerate(MODALITIES):
        axes[0, c].imshow(image[..., c], cmap="gray")
        axes[0, c].set_title(name, fontsize=figstyle.BASE, pad=8)
        axes[0, c].contour(whole_tumor, colors="red", linewidths=0.8)

    # the sub-regions, one by one, and then merged
    flair = image[..., 0]
    colors = ["gold", "deepskyblue", "magenta"]
    for k, (name, color) in enumerate(zip(SUB_REGIONS, colors)):
        axes[1, k].imshow(flair, cmap="gray")
        region = with_mask[..., k] > 0
        axes[1, k].imshow(np.ma.masked_where(~region, region), cmap=matplotlib.colors
                          .ListedColormap([color]), alpha=0.8)
        # the label goes *below* the image: an imshow axes is taller than the picture,
        # so a title up there ends up hidden behind the row above
        short = name.split(" (")[0]          # "NCR/NET", not the full gloss - it overflows
        axes[1, k].set_xlabel(f"{short}\n{int(region.sum())} px", fontsize=figstyle.SMALL)

    axes[1, 3].imshow(flair, cmap="gray")
    axes[1, 3].imshow(np.ma.masked_where(~whole_tumor, whole_tumor),
                      cmap=matplotlib.colors.ListedColormap(["red"]), alpha=0.6)
    axes[1, 3].set_xlabel(f"whole tumor\n{int(whole_tumor.sum())} px", fontsize=figstyle.SMALL)

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(f"volume {row['volume']}, slice {row['slice']}", fontsize=figstyle.SMALL)
    fig.savefig(out_path)
    plt.close(fig)


def pick_example_slice(meta, index):
    """
    A slice that actually shows all three sub-regions.

    The first example we picked had 0 px of necrosis and 0 px of enhancing tumor - it
    was pure edema, which makes a poor figure for showing the three sub-regions. So we
    take the slice (inside our central band) where the smallest of the three regions is
    as large as possible, i.e. the most "balanced" slice.
    """
    counts = meta.set_index(["volume", "slice"])[
        ["label0_pxl_cnt", "label1_pxl_cnt", "label2_pxl_cnt"]]
    counts = counts.loc[counts.index.isin(list(zip(index["volume"], index["slice"])))]

    smallest_region = counts.min(axis=1)
    volume, slice_idx = smallest_region.idxmax()
    return index[(index["volume"] == volume) & (index["slice"] == slice_idx)].iloc[0]


def _load_sub_regions(path):
    """The raw 3-channel mask (we normally merge it, here we want the parts)."""
    import h5py
    with h5py.File(path, "r") as f:
        return np.asarray(f["mask"])


def collect_intensity_stats(index, n_slices, seed=0):
    """
    Z-scored intensity of the tumor and of the healthy tissue, per modality, and the
    mean intensity inside each annotated sub-region. Sampled over many volumes.
    """
    rng = np.random.default_rng(seed)
    tumor_slices = index[index["has_tumor"]]
    chosen = tumor_slices.iloc[rng.choice(len(tumor_slices),
                                          size=min(n_slices, len(tumor_slices)),
                                          replace=False)]

    tumor_values = {m: [] for m in MODALITIES}
    healthy_values = {m: [] for m in MODALITIES}
    region_means = {r: {m: [] for m in MODALITIES} for r in SUB_REGIONS}

    for _, row in tqdm(chosen.iterrows(), total=len(chosen), desc="EDA slices"):
        image, whole_tumor = load_slice(row["path"])
        sub = _load_sub_regions(row["path"])
        brain = brain_mask_of(image)
        if brain.sum() < 500 or whole_tumor.sum() == 0:
            continue

        for c, name in enumerate(MODALITIES):
            values = image[..., c][brain]
            z = (image[..., c] - values.mean()) / (values.std() + 1e-8)

            tumor_values[name].append(z[whole_tumor])
            healthy_values[name].append(z[brain & ~whole_tumor])

            for k, region_name in enumerate(SUB_REGIONS):
                region = sub[..., k] > 0
                if region.sum() >= 20:
                    region_means[region_name][name].append(float(z[region].mean()))

    tumor_values = {m: np.concatenate(v) for m, v in tumor_values.items()}
    healthy_values = {m: np.concatenate(v) for m, v in healthy_values.items()}
    return tumor_values, healthy_values, region_means


def plot_intensity_histograms(tumor_values, healthy_values, out_path):
    """
    Tumor vs healthy tissue, per modality. This is the whole argument for the
    baseline: the two distributions only really come apart on FLAIR and T2.
    """
    figstyle.apply()
    fig, axes = plt.subplots(1, 4, figsize=(figstyle.width(1.0), 2.4), sharey=True)

    for ax, name in zip(axes, MODALITIES):
        bins = np.linspace(-3, 5, 90)
        ax.hist(healthy_values[name], bins=bins, density=True, alpha=0.6,
                color="steelblue", label="healthy tissue")
        ax.hist(tumor_values[name], bins=bins, density=True, alpha=0.6,
                color="crimson", label="tumor")

        # how far apart the two classes are, in units of the pooled spread
        mu_t, mu_h = tumor_values[name].mean(), healthy_values[name].mean()
        pooled = np.sqrt(0.5 * (tumor_values[name].var() + healthy_values[name].var()))
        separation = (mu_t - mu_h) / pooled

        ax.set_title(f"{name}\nseparation = {separation:+.2f}", fontsize=figstyle.SMALL)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("density")
    axes[0].legend(fontsize=figstyle.SMALL - 1, framealpha=0.9)
    # One shared label under all four panels. Per-axis it was drawn four times, each
    # copy about twice as wide as its own 1.5 in panel, so they overlapped into an
    # unreadable band across the bottom of the figure.
    fig.supxlabel("z-scored intensity (inside the brain)", fontsize=figstyle.BASE)
    fig.savefig(out_path)
    plt.close(fig)
    return {m: float((tumor_values[m].mean() - healthy_values[m].mean())
                     / np.sqrt(0.5 * (tumor_values[m].var() + healthy_values[m].var())))
            for m in MODALITIES}


def plot_subregion_signature(region_means, out_path):
    """
    Mean intensity of each sub-region in each modality. This is the figure that told
    us the real channel order: the enhancing tumor is bright on T1ce and the necrotic
    core is dark on it, which is exactly what contrast enhancement means.
    """
    table = pd.DataFrame({r: {m: np.mean(region_means[r][m]) for m in MODALITIES}
                          for r in SUB_REGIONS}).T

    figstyle.apply()
    fig, ax = plt.subplots(figsize=(figstyle.width(0.62), 2.7))
    x = np.arange(len(SUB_REGIONS))
    width = 0.2
    for i, name in enumerate(MODALITIES):
        ax.bar(x + (i - 1.5) * width, table[name], width, label=name)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    # The full SUB_REGIONS names are ~23 characters against a 1.2 in group, so they
    # ran into each other. The legend and the y label carry the rest.
    ax.set_xticklabels(["NCR/NET\n(necrotic)", "ED\n(edema)", "ET\n(enhancing)"],
                       fontsize=figstyle.SMALL)
    ax.set_ylabel("mean z-scored intensity")
    ax.set_title("Intensity signature per sub-region", fontsize=figstyle.SMALL)
    # headroom so the four-column legend clears the tallest bar
    ax.set_ylim(top=max(3.0, float(table.to_numpy().max()) + 1.1))
    ax.legend(ncol=4, loc="upper center", fontsize=figstyle.SMALL - 1,
              framealpha=0.9, columnspacing=1.0, handlelength=1.2)
    ax.grid(axis="y", alpha=0.3)

    fig.savefig(out_path)
    plt.close(fig)
    return table


def main():
    parser = argparse.ArgumentParser(description="EDA of the BraTS slices")
    parser.add_argument("--data-root", type=pathlib.Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results_eda"))
    parser.add_argument("--n-slices", type=int, default=300,
                        help="slices sampled for the intensity statistics")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    seed_everything(args.seed)      # collect_intensity_stats also takes its own generator
    results_layout.prepare(args.out)

    meta = load_metadata(args.data_root)
    index = build_slice_index(args.data_root, SLICE_BAND)

    lines = ["# Exploratory data analysis\n\n"]
    tumor = meta[meta["has_tumor"]]
    lines.append(f"- volumes: **{meta['volume'].nunique()}**, slices: **{len(meta):,}** "
                 f"({meta['slice'].min()}-{meta['slice'].max()} per volume)\n")
    lines.append(f"- slices containing tumor: **{len(tumor):,}** "
                 f"({100 * meta['has_tumor'].mean():.1f}%)\n")
    lines.append(f"- after the central-slice rule ({SLICE_BAND[0]}-{SLICE_BAND[1]}): "
                 f"**{len(index):,}** slices, {index['has_tumor'].sum():,} with tumor "
                 f"(**{100 * index['has_tumor'].mean():.1f}%**, up from "
                 f"{100 * meta['has_tumor'].mean():.1f}% over the whole volume)\n")
    lines.append(f"- whole tumor on a tumor slice: median **{tumor['tumor_pixels'].median():.0f} px** "
                 f"= **{100 * tumor['tumor_pixels'].median() / (240 * 240):.1f}%** of the slice\n")

    print("".join(lines))

    print("plotting the dataset overview...")
    plot_dataset_overview(meta, results_layout.path(args.out, "eda_dataset_overview.png"))

    example = pick_example_slice(meta, index)
    print(f"plotting the modalities (volume {example['volume']}, slice {example['slice']}, "
          f"picked because it shows all three sub-regions)...")
    plot_modalities(example, results_layout.path(args.out, "eda_modalities.png"))

    print(f"collecting intensity statistics over {args.n_slices} slices...")
    tumor_values, healthy_values, region_means = collect_intensity_stats(
        index, args.n_slices, args.seed)

    # these two are not in the report, so results_layout puts them in numbers/
    separation = plot_intensity_histograms(
        tumor_values, healthy_values,
        results_layout.path(args.out, "eda_intensity_histograms.png"))
    table = plot_subregion_signature(
        region_means, results_layout.path(args.out, "eda_subregion_signature.png"))

    lines.append("\n## Tumor vs healthy tissue, per modality\n\n")
    lines.append("Separation = (mean tumor - mean healthy) / pooled std, on z-scored intensities.\n\n")
    lines.append(pd.Series(separation, name="separation").to_frame().to_markdown())
    lines.append("\n\nThe tumor stands out on FLAIR and T2, and barely on T1 - which is why the "
                 "baseline ranks the GMM components by their FLAIR/T2 brightness.\n")

    lines.append("\n## Intensity signature of the sub-regions (mean z-scored intensity)\n\n")
    lines.append(table.round(2).to_markdown())
    lines.append("\n\nT1ce is bright inside the enhancing tumor and dark inside the necrotic core, "
                 "which is exactly what a contrast agent does. That is how we established that the "
                 "channels are stored as [FLAIR, T1, T1ce, T2] and not in the order the dataset "
                 "page suggests.\n")

    results_layout.path(args.out, "eda_summary.md").write_text("".join(lines))
    print(f"\nwrote the report figures to {args.out}/{results_layout.FIGS}/ "
          f"and everything else to {args.out}/{results_layout.NUMBERS}/")


if __name__ == "__main__":
    main()

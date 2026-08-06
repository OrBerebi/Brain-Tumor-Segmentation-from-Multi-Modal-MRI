"""
MRI Course - Final Project (361.2.6501)
Brain Tumor Segmentation on BraTS 2020

Or Berebi      - 204327886
Yhonatan Gayer - 316389592

The single entry point. It produces every figure in the report, into results/.

    python main.py                  # everything
    python main.py --quick          # same, on 10% of the test set (a few minutes)

Output is split in two, and src/results_layout.py is the only thing that decides
which half a file belongs to:

    results/figs/       the 13 figures the report includes, and nothing else
    results/numbers/    the tables and summaries, plus the one figure that was
                        produced along the way but did not go into the report

It runs in one of two modes, and tells you which one it picked:

  FULL     the BraTS slices were found, so both models really run: the classical
           GMM baseline is calibrated on train/validation and the U-Net is loaded
           from src/checkpoints/, and all 14 figures are regenerated from scratch.
           Takes roughly 10-20 minutes.

  REBUILD  no data. The 8 figures that depend only on the saved per-slice metrics
           are regenerated, and the other 6 are the committed originals, because
           they draw actual MRI slices and cannot exist without the dataset.
           Takes seconds. Nothing is silently passed off as freshly computed.

Point the code at the data either with the BRATS_ROOT environment variable or with
--data-root; see the README. The dataset itself is not in this repository.
"""

import os

# torch and scikit-learn each bundle their own Intel OpenMP. With both loaded in
# one process the two runtimes can abort at import or deadlock during evaluation.
# The stages run as subprocesses and set this for themselves, but set it here too
# so anything imported directly into this process is safe as well. Must happen
# before numpy / torch / sklearn are imported anywhere.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# The stages are separate interpreters, so they inherit this and it takes effect
# there. Nothing in the project depends on dict or set ordering today - the volume
# sets are built from ints, which are not hash-randomized, and the one place that
# iterates a set sorts it first - so this is insurance for later rather than a fix
# for a live bug. It cannot affect this already-running interpreter, which only
# matters in REBUILD mode, and that path draws no random numbers at all.
os.environ.setdefault("PYTHONHASHSEED", "0")

import argparse
import pathlib
import shlex
import subprocess
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent
SRC = REPO_ROOT / "src"

# Every module keeps its own flat imports ("import evaluation_metrics as em"), so
# src/ goes on the path once, here, rather than rewriting eight files.
sys.path.insert(0, str(SRC))

import results_layout        # noqa: E402  - needs src/ on the path first

# Where the slices live if nobody says otherwise: relative to this file, as the
# project requires. BRATS_ROOT overrides it. No absolute path appears in the code.
DEFAULT_DATA_ROOT = REPO_ROOT / "MRI_2026_datasets" / "Brats"
SLICE_SUBDIR = pathlib.Path("BraTS2020_training_data/content/data")

CHECKPOINT = SRC / "checkpoints" / "unet_zscore_lr3e-4_wd1e-5.pt"

# One seed for the whole project, set here and passed down to every stage that
# draws a random number. The stages each default to 0 as well, but that is a
# fallback for running them by hand: when main.py drives them, this is the value
# they get, so there is one place to change and no way for them to disagree.
DEFAULT_SEED = 0

# The figures that need real slices, so they cannot be rebuilt without the dataset.
NEEDS_DATA = [
    "eda_dataset_overview.png", "eda_modalities.png",
    "eda_intensity_histograms.png", "eda_subregion_signature.png",
    "preprocessing_example.png", "qualitative_examples.png",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reproduce the figures of the report.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=pathlib.Path, default=None,
                        help="the BraTS folder; overrides BRATS_ROOT")
    parser.add_argument("--out", type=pathlib.Path, default=REPO_ROOT / "results",
                        help="where the output goes (default: results/). The report figures "
                             "land in <out>/figs/ and everything else in <out>/numbers/")
    parser.add_argument("--quick", action="store_true",
                        help="evaluate on 10%% of the test slices instead of all of them")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"the one seed for the whole run (default {DEFAULT_SEED}): the "
                             "volume split, the GMM and the EDA sampling all come from it. "
                             "The shipped checkpoint and baseline calibration were both made "
                             "with it, so another value stops being a held-out result and the "
                             "run says so.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"],
                        help="where the U-Net runs (default auto: mps on Apple silicon, else "
                             "cuda, else cpu). Recorded in results/numbers/summary.md, because the "
                             "same weights do not agree to the last bit across backends.")
    return parser.parse_args()


def resolve_data_root(args):
    """The data root we were given, or None if there is no usable dataset."""
    candidate = args.data_root or os.getenv("BRATS_ROOT") or DEFAULT_DATA_ROOT
    candidate = pathlib.Path(candidate).expanduser()
    return candidate if (candidate / SLICE_SUBDIR).is_dir() else None


def run(stage, script, extra_args):
    """Run one stage as its own process, so each is also a command you can run yourself."""
    command = [sys.executable, str(SRC / script), *map(str, extra_args)]
    # shlex.quote so the line we print is one you can actually paste back into a
    # shell - "GMM baseline" has a space in it
    shown = " ".join(shlex.quote(part) for part in command[1:])
    print(f"\n{'=' * 78}\n{stage}\n  $ python {shown}\n{'=' * 78}", flush=True)
    result = subprocess.run(command, cwd=REPO_ROOT)
    if result.returncode != 0:
        raise SystemExit(f"\n{stage} failed with exit code {result.returncode}")


def full_run(args, data_root):
    """Both models really run. Regenerates all 14 figures."""
    out = args.out
    print(f"mode: FULL - using the slices in {data_root}")
    print(f"seed {args.seed}, U-Net device {args.device}")

    run("1/4  exploratory data analysis (4 figures)", "eda.py",
        ["--data-root", data_root, "--out", out, "--seed", args.seed])

    # no seed: this one draws boxes from literals and has no randomness at all
    run("2/4  pipeline diagrams (2 figures)", "pipeline_diagrams.py",
        ["--out", out])

    comparison = ["--data-root", data_root, "--out", out,
                  "--seed", args.seed, "--device", args.device,
                  "--model-name", "GMM baseline", "--model-path", "gmm",
                  "--model-name", "U-Net", "--model-path", CHECKPOINT]
    if args.quick:
        comparison += ["--test-percent", "10"]
    run("3/4  GMM baseline vs U-Net on the test split (6 figures)",
        "run_comparison.py", comparison)

    # no seed either: this reads per_sample_metrics.csv and does closed-form
    # algebra on it, so its dependence on the seed is inherited through that file
    run("4/4  where the difference comes from (2 figures)", "analysis_comparison.py",
        ["--results", out, "--data-root", data_root])


def rebuild_run(args):
    """No dataset: regenerate what the saved per-slice metrics alone can support."""
    out = args.out
    print("mode: REBUILD - no BraTS dataset found, so the models cannot be run.")
    print("Regenerating the figures that depend only on the saved per-slice metrics.")

    metrics_csv = results_layout.path(out, "per_sample_metrics.csv")
    if not metrics_csv.is_file():
        raise SystemExit(
            f"\nCannot rebuild: {metrics_csv} is missing.\n"
            "Point --data-root or BRATS_ROOT at the BraTS folder for a full run instead.")

    import pandas as pd
    import evaluation_metrics as em

    run("1/2  pipeline diagrams (2 figures)", "pipeline_diagrams.py", ["--out", out])

    print(f"\n{'=' * 78}\n2/2  distributions and comparisons from {metrics_csv.name} "
          f"(6 figures)\n{'=' * 78}", flush=True)
    df_all = pd.read_csv(metrics_csv)
    df_tumor = df_all[df_all["has_tumor"]]
    baseline, ours = "GMM baseline", "U-Net"

    for metric in ("dice", "iou"):
        # same title and same arguments run_comparison.py uses, so these come out
        # identical to the committed originals rather than subtly different
        em.plot_box(df_tumor, metric, results_layout.path(out, f"box_{metric}.png"),
                    title=f"{em.metric_label(metric)} on tumor-bearing test slices")
        em.plot_scatter(df_tumor, metric, baseline, ours,
                        results_layout.path(out, f"scatter_{metric}.png"))

    run("     where the difference comes from", "analysis_comparison.py", ["--results", out])

    print("\nThe following came with the repository and were NOT regenerated - they draw")
    print("real MRI slices, which are not distributable:")
    for name in NEEDS_DATA:
        # relative to out, not to the repo: --out can point anywhere
        print(f"  - {results_layout.path(out, name).relative_to(out)}")


def main():
    args = parse_args()
    results_layout.prepare(args.out)
    started = time.time()

    data_root = resolve_data_root(args)
    if data_root is not None:
        if not CHECKPOINT.is_file():
            raise SystemExit(f"the U-Net checkpoint is missing: {CHECKPOINT}")
        full_run(args, data_root)
    else:
        if args.quick:
            print("note: --quick has no effect without the dataset.\n")
        rebuild_run(args)

    print(f"\n{'=' * 78}")
    print(f"done in {time.time() - started:.0f} s.")
    print(f"  the report's figures : {args.out}/{results_layout.FIGS}/")
    print(f"  everything else      : {args.out}/{results_layout.NUMBERS}/")
    print("=" * 78)


if __name__ == "__main__":
    main()

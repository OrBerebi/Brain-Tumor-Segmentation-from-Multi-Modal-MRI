"""
MRI Course - Final Project (361.2.6501)
Brain Tumor Segmentation

Or Berebi      - 204327886
Yhonatan Gayer - 316389592

Main analysis script: builds the data splits, runs every model on the test
slices, computes the metrics and writes the tables and figures to results/.

Example:
    python main.py --n-volumes 12          # quick run on a small subset
    python main.py                         # all 369 volumes
"""

import os

# torch and scikit-learn each bundle their own Intel OpenMP (libiomp5). With both
# loaded in one process - which every multi-model run does (the GMM is sklearn,
# the U-Net is torch) - the two runtimes deadlock inside __kmp_wait_template and
# the eval hangs right after the first slice (the first one where both models
# ran). It is worse here because the mri_final env is an x86 build under Rosetta.
# Allowing the duplicate library and pinning the thread pools to one avoids the
# deadlock. This MUST run before numpy / torch / sklearn are imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import pathlib
import re
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

import evaluation_metrics as em
from models import GMMTumorSegmenter, UNetTumorSegmenter
from preprocessing import (DEFAULT_DATA_ROOT, DEFAULT_STEPS, Preprocessor,
                           build_slice_index, load_and_preprocess, load_slice,
                           split_by_volume, swap_normalization)
from reproducibility import environment_report, make_deterministic, seed_everything
import results_layout

REPORTED_METRICS = ["dice", "iou", "sensitivity", "precision", "specificity"]

# train / val / test, by volume. Named here rather than left to split_by_volume's
# default so the checkpoint guard has something to compare against.
DEFAULT_FRACTIONS = (0.6, 0.15, 0.25)

# The baseline's calibrated configuration: the candidate mask chosen on the
# VALIDATION split and the GMM hyper-parameters calibrated on the TRAINING split.
# These are the values behind every baseline number in the report, and the run
# that produced them is recorded in results/numbers/pipeline_selection_val.csv.
#
# We ship them rather than re-deriving them on every run, for the same reason we
# ship the U-Net's weights instead of retraining it: calibration is part of
# fitting the model, and re-fitting it is not free of consequences here. The grid
# is nearly tied at the top - flair_percentile=50 with CSF suppression scores
# 0.6550 on validation and flair_percentile=70 without it scores 0.6531 - so
# floating-point differences between machines (a different LAPACK build is
# enough) can reverse the ranking, and the two configurations differ by about
# 0.009 Dice on test. Re-deriving would make the reported number depend on the
# reader's math libraries.
#
# Pass --recalibrate to run the grid search again and use whatever it picks.
CALIBRATED_BASELINE = {
    "flair_percentile": 50,
    "suppress_csf": True,
    "n_components": 4,
    "n_tumor_components": 2,
    "score_rule": "mean",
    "min_area": 150,
}

# --model_path values that mean "the classical GMM baseline" rather than a file.
REFERENCE_ALIASES = {"gmm", "baseline", "reference", "benchmark"}


def parse_args():
    parser = argparse.ArgumentParser(description="Brain tumor segmentation - baseline analysis")
    parser.add_argument("--data-root", type=pathlib.Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results"))
    parser.add_argument("--slice-range", type=int, nargs=2, default=[60, 100],
                        help="central slices to use (inclusive), the same rule for every volume")
    parser.add_argument("--n-volumes", type=int, default=None,
                        help="use only this many volumes (for a quick run)")
    parser.add_argument("--max-test-slices", type=int, default=None,
                        help="cap the number of test slices (for a quick run)")
    parser.add_argument("--test-percent", type=int, default=None, metavar="PCT",
                        help="evaluate on only this percentage (1-100) of the test slices, "
                             "sampled at random with the run seed. Omitted = the whole test "
                             "set. Applied before --max-test-slices.")
    parser.add_argument("--max-val-slices", type=int, default=40,
                        help="validation slices used to choose the candidate mask")
    parser.add_argument("--calib-slices", type=int, default=40,
                        help="training slices used to calibrate the baseline")
    parser.add_argument("--recalibrate", action="store_true",
                        help="re-run the candidate-mask grid search on validation instead of "
                             "using the shipped calibration (see CALIBRATED_BASELINE)")
    parser.add_argument("--norm", choices=["zscore", "piecewise"], default="zscore",
                        help="intensity normalization: the plain per-modality z-score, "
                             "or the HW1 piecewise landmark standardization")
    parser.add_argument("--unet-checkpoint", type=pathlib.Path, default=None,
                        help="[legacy] a train.py checkpoint. Equivalent to evaluating "
                             "the GMM baseline next to one U-Net; --model-name/--model-path "
                             "is the general form.")
    # Flags are spelled with dashes, as everywhere else in the project. The
    # underscore spellings are kept as aliases because the .vscode launch configs
    # and the cluster jobs already on the queue were written with them.
    parser.add_argument("--model-name", "--model_name", action="append", default=None,
                        dest="model_name", metavar="NAME",
                        help="display name of a model to evaluate (repeatable). Paired, in "
                             "order, with --model-path. Used as the label in every table and "
                             "figure, so keep it short and unique.")
    parser.add_argument("--model-path", "--model_path", action="append", default=None,
                        dest="model_path", metavar="PATH",
                        help="what that model is (repeatable): either a .pt checkpoint written "
                             f"by train.py, or one of {sorted(REFERENCE_ALIASES)} for the "
                             "classical GMM baseline. Repeat --model-name/--model-path to put "
                             "several models side by side in one run.")
    parser.add_argument("--seed", type=int, default=0,
                        help="the one seed for the run: the volume split, the GMM, and any "
                             "sub-sampling of the test set all come from it. The shipped "
                             "checkpoint and baseline calibration were both produced with 0, "
                             "so anything else stops being a held-out result (you will be told).")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"],
                        help="where the U-Net runs. auto takes mps on Apple silicon, else cuda, "
                             "else cpu. The same weights do not agree to the last bit across "
                             "backends, so summary.md records which one was used.")
    return parser.parse_args()


def build_splits(args):
    index = build_slice_index(args.data_root, tuple(args.slice_range))
    splits = split_by_volume(index, seed=args.seed, fractions=DEFAULT_FRACTIONS,
                             n_volumes=args.n_volumes)

    # make sure no patient ended up in two splits
    volumes = {name: set(df["volume"]) for name, df in splits.items()}
    assert not (volumes["train"] & volumes["test"]), "volume leaked between train and test"
    assert not (volumes["val"] & volumes["test"]), "volume leaked between val and test"

    print(f"slices {args.slice_range[0]}-{args.slice_range[1]} of each volume")
    for name, df in splits.items():
        print(f"  {name:5s}: {len(volumes[name]):3d} volumes, {len(df):5d} slices "
              f"({df['has_tumor'].sum()} with tumor)")
    return splits


def make_preprocessor(flair_percentile, suppress_csf, norm="zscore"):
    """
    The pipeline, with the candidate-mask settings we want to try. Everything is
    taken from DEFAULT_STEPS except the normalization, which --norm can swap so
    the two methods can be compared on exactly the same footing.
    """
    return Preprocessor(
        swap_normalization(DEFAULT_STEPS, norm),
        step_kwargs={"candidate_mask": {"flair_percentile": flair_percentile,
                                        "suppress_csf": suppress_csf}})


def preprocess_for_models(raw, models, preprocessor):
    """
    Pre-process a raw slice once per distinct pipeline.

    The two models do not want the same input: the baseline needs the candidate
    mask to have any chance at all, while the U-Net has to see the whole brain.
    A model that carries its own .preprocessor (our model does, it comes out of
    the checkpoint) is fed by that one; everything else gets the shared pipeline
    chosen on the validation split. The h5 file is still read only once.
    """
    outputs = {}
    for model in models:
        prep = getattr(model, "preprocessor", None) or preprocessor
        if id(prep) not in outputs:
            outputs[id(prep)] = prep(raw)
        yield model, outputs[id(prep)]


def run_models(models, index, preprocessor, desc="slices"):
    """Run every model on every slice and collect the predictions."""
    records = []
    for _, row in tqdm(index.iterrows(), total=len(index), desc=desc):
        raw, gt = load_slice(row["path"])

        for model, (image, ctx) in preprocess_for_models(raw, models, preprocessor):
            pred = model.predict(image, ctx)
            records.append({
                "volume": int(row["volume"]),
                "slice": int(row["slice"]),
                "has_tumor": bool(row["has_tumor"]),
                "model": model.name,
                "pred": pred,
                "gt": gt,
            })
    return records


def shipped_baseline(args):
    """
    The baseline with its calibration already applied - the default path.

    Nothing is fitted here and no split is touched: CALIBRATED_BASELINE holds the
    candidate mask that won on validation and the hyper-parameters that won on
    train, exactly as recorded in results/pipeline_selection_val.csv. This is what
    makes `python main.py` reproduce the reported 0.700 on any machine.
    """
    config = dict(CALIBRATED_BASELINE)
    preprocessor = make_preprocessor(config["flair_percentile"],
                                     config["suppress_csf"], args.norm)
    model = GMMTumorSegmenter(n_components=config["n_components"],
                              n_tumor_components=config["n_tumor_components"],
                              score_rule=config["score_rule"],
                              min_area=config["min_area"],
                              seed=args.seed)
    print(f"\nbaseline calibration (shipped, chosen on train/validation): "
          f"flair_percentile={config['flair_percentile']}, "
          f"suppress_csf={config['suppress_csf']}, K={config['n_components']}, "
          f"tumor components={config['n_tumor_components']}, "
          f"rule={config['score_rule']}, min_area={config['min_area']}")
    print("  (pass --recalibrate to re-derive it on the validation split instead)")
    return preprocessor, model


def check_split_matches(unet, args):
    """
    Refuse to report a leaked result silently.

    The split is drawn by shuffling whole volumes with the run seed, so a different
    seed - or a different slice band, or --n-volumes - produces a different test
    set. The shipped checkpoint was trained on the seed-0 split: evaluate it
    against any other one and most of what it trained on lands in "test", which
    inflates its Dice into something meaningless.

    A warning, not an error. Probing seed sensitivity is a legitimate thing to
    want; doing it without noticing is not. Returns the list of mismatches so
    write_report can put the same warning in summary.md, where the number is.
    """
    info = getattr(unet, "checkpoint_info_", {}) or {}
    trained_seed = info.get("seed")
    trained_range = list(info.get("slice_range") or [])
    trained_fractions = list(info.get("fractions") or [])

    mismatches = []
    if trained_seed is not None and trained_seed != args.seed:
        mismatches.append(f"seed {args.seed} (trained with {trained_seed})")
    if trained_range and trained_range != list(args.slice_range):
        mismatches.append(f"slices {list(args.slice_range)} (trained on {trained_range})")
    if trained_fractions and trained_fractions != list(DEFAULT_FRACTIONS):
        mismatches.append(f"fractions {list(DEFAULT_FRACTIONS)} (trained on {trained_fractions})")
    if args.n_volumes is not None:
        mismatches.append(f"--n-volumes {args.n_volumes} (trained on every volume)")

    if mismatches:
        print(f"\n{'!' * 78}")
        print(f"WARNING: {unet.name} is being evaluated on a split it was not held out from.")
        for item in mismatches:
            print(f"  - this run uses {item}")
        print("Volumes this network TRAINED on are now in the test split, so the numbers")
        print("below are not a held-out result. Use --seed 0 on the full dataset to")
        print("reproduce the report.")
        print("!" * 78)
    return mismatches


def choose_pipeline(splits, args):
    """
    Pick the candidate-mask settings on the VALIDATION split.

    The candidate mask is a trade-off: the tighter it is, the larger the share of
    the tumor among the pixels the GMM fits (which is what the GMM needs), but the
    more real tumor pixels we throw away for good. There is no way to reason our
    way to the right percentile, so we try a few, fit the baseline on the training
    split for each of them, and keep the one with the best Dice on the validation
    split. The test split is not touched here.
    """
    val = splits["val"]
    val = val[val["has_tumor"]]
    if args.max_val_slices is not None and len(val) > args.max_val_slices:
        val = val.sample(args.max_val_slices, random_state=args.seed)

    rows = []
    best = None
    for flair_percentile in [None, 50, 60, 70]:
        for suppress_csf in ([False] if flair_percentile is None else [False, True]):
            preprocessor = make_preprocessor(flair_percentile, suppress_csf, args.norm)
            model = GMMTumorSegmenter(seed=args.seed)
            model.fit(splits["train"], preprocessor,
                      max_slices=args.calib_slices, verbose=False)

            records = run_models([model], val, preprocessor, desc="  val")
            mean_dice = float(em.evaluate_dataset(records, ["dice"])["dice"].mean())

            rows.append({"flair_percentile": flair_percentile,
                         "suppress_csf": suppress_csf,
                         "K": model.n_components,
                         "n_tumor": model.n_tumor_components,
                         "rule": model.score_rule,
                         "min_area": model.min_area,
                         "val_dice": mean_dice})
            if best is None or mean_dice > best[0]:
                best = (mean_dice, flair_percentile, suppress_csf, model)

    table = pd.DataFrame(rows)
    print("\nchoosing the candidate mask on the validation split:")
    print(table.to_string(index=False))

    _, flair_percentile, suppress_csf, model = best
    print(f"\nchosen: flair_percentile={flair_percentile}, suppress_csf={suppress_csf} "
          f"(val Dice={best[0]:.3f})")
    return make_preprocessor(flair_percentile, suppress_csf, args.norm), model, table


def _slug(name):
    """A filesystem-safe version of a model name, for the per-pair scatter files."""
    return re.sub(r"[^0-9a-zA-Z]+", "-", name).strip("-").lower() or "model"


def is_reference(path):
    """True if a --model_path means the GMM baseline rather than a checkpoint file."""
    return str(path).lower() in REFERENCE_ALIASES


def resolve_model_specs(args):
    """
    Turn the CLI into an ordered list of (display_name, path_or_alias).

    The new interface is --model-name/--model-path, repeated and paired in order.
    The two legacy shapes still work: --unet-checkpoint is "GMM baseline plus one
    U-Net", and no model flag at all is "the GMM baseline on its own".
    """
    names, paths = args.model_name or [], args.model_path or []
    if names or paths:
        if len(names) != len(paths):
            raise SystemExit(
                f"--model-name given {len(names)} time(s) but --model-path {len(paths)} "
                f"time(s); they are paired, so provide the same number of each.")
        specs = list(zip(names, paths))
    elif args.unet_checkpoint is not None:
        specs = [("GMM baseline", "gmm"), ("U-Net", str(args.unet_checkpoint))]
    else:
        specs = [("GMM baseline", "gmm")]

    labels = [name for name, _ in specs]
    dupes = sorted({n for n in labels if labels.count(n) > 1})
    if dupes:
        raise SystemExit(f"duplicate --model-name {dupes}; the name labels a table row and a "
                         f"figure column, so each model needs a unique one.")
    return specs


def build_models(specs, splits, args):
    """
    Instantiate every requested model, in the given order.

    A reference spec (path in REFERENCE_ALIASES) is the GMM baseline: calibrated
    on train, candidate mask chosen on val by choose_pipeline. A .pt spec is one
    of our U-Nets, rebuilt from its checkpoint with the pipeline and threshold it
    was trained with. Both end up behind the same predict() interface, so the
    rest of main.py does not care which is which - N models plot side by side.

    Returns (models, display_preprocessor, val_table): display_preprocessor feeds
    the models that carry no pipeline of their own (the GMM) and the
    pre-processing example figure; val_table is the GMM calibration table, or None
    if no reference was requested.
    """
    references = [name for name, path in specs if is_reference(path)]
    if len(references) > 1:
        raise SystemExit(f"more than one reference model requested ({references}); the GMM "
                         f"baseline is a single calibrated model, so list it once.")

    gmm, display_preprocessor, val_table = None, None, None
    if references:                                 # calibrate the GMM exactly once
        if args.recalibrate:
            display_preprocessor, gmm, val_table = choose_pipeline(splits, args)
        else:
            display_preprocessor, gmm = shipped_baseline(args)

    models = []
    for name, path in specs:
        if is_reference(path):
            gmm.name = name                        # label it as the user asked
            models.append(gmm)
            print(f"{name}: GMM baseline (K={gmm.n_components}, "
                  f"tumor components={gmm.n_tumor_components}, min_area={gmm.min_area})")
        else:
            checkpoint = pathlib.Path(path)
            if not checkpoint.exists():
                raise SystemExit(f"checkpoint not found: {checkpoint}")
            unet = UNetTumorSegmenter.from_checkpoint(checkpoint, device=args.device)
            unet.name = name
            unet.split_mismatches_ = check_split_matches(unet, args)
            models.append(unet)
            print(f"{name}: {checkpoint} (epoch {unet.checkpoint_info_['epoch']}, "
                  f"val Dice {unet.checkpoint_info_['val_dice']:.4f}, "
                  f"threshold {unet.threshold:.2f}, device {unet.device})")
            print(f"       pre-processing: {unet.preprocessor}")

    # With no GMM in the mix nothing calibrated a shared pipeline, so borrow the
    # first model's own for the display figure (it is never used to run the
    # models - each U-Net carries its pipeline in preprocess_for_models).
    if display_preprocessor is None:
        display_preprocessor = (getattr(models[0], "preprocessor", None)
                                or make_preprocessor(None, False, args.norm))
    return models, display_preprocessor, val_table


def pick_examples(df, models, test_index, preprocessor, n=4):
    """
    Pick a few slices to show in the report.

    One model: best / typical / weak / worst by Dice. Two models: the four cases
    the project asks for (both good, both bad, and one where each wins). Three or
    more: best and worst by the mean over models, plus the two slices where the
    models disagree most - which is what a multi-model comparison is there to show.
    """
    tumor_only = df[df["has_tumor"]]
    names = [m.name for m in models]
    wide = tumor_only.pivot_table(index=["volume", "slice"], columns="model", values="dice")

    if len(names) == 2:
        baseline, ours = names[0], names[1]
        gap = wide[ours] - wide[baseline]
        both = wide[[baseline, ours]].mean(axis=1)
        picks = [
            (both.idxmax(), "both models did well"),
            (both.idxmin(), "both models failed"),
            (gap.idxmin(), f"{baseline} better than {ours}"),
            (gap.idxmax(), f"{ours} better than {baseline}"),
        ]
    elif len(names) == 1:
        scores = wide[names[0]].sort_values()
        picks = [
            (scores.index[-1], f"best slice for {names[0]}"),
            (scores.index[len(scores) // 2], "typical slice"),
            (scores.index[len(scores) // 4], "weak slice"),
            (scores.index[0], f"worst slice for {names[0]}"),
        ]
    else:
        grid = wide[names].dropna()
        mean = grid.mean(axis=1)
        spread = grid.max(axis=1) - grid.min(axis=1)          # how much they disagree
        disagreement = spread.sort_values()
        picks = [
            (mean.idxmax(), "all models did well"),
            (mean.idxmin(), "all models failed"),
            (disagreement.index[-1], "models disagree most"),
            (disagreement.index[-2], "models disagree (2nd)"),
        ]
    picks = picks[:n]

    examples = []
    for (volume, slice_idx), caption in picks:
        row = test_index[(test_index["volume"] == volume) &
                         (test_index["slice"] == slice_idx)].iloc[0]
        raw, gt = load_slice(row["path"])
        display_image, _ = preprocessor(raw)          # what the figure shows (FLAIR)

        # the models are deterministic (fixed random_state / eval mode), so
        # re-running them here gives exactly the masks that produced the scores
        # above - each one through its own pipeline, as in run_models
        preds = {m.name: m.predict(image, ctx)
                 for m, (image, ctx) in preprocess_for_models(raw, models, preprocessor)}
        # short: the row label is a narrow column beside a cropped brain, and the
        # caption of the figure names the four cases in full
        scores = " / ".join(f"{em.dice(preds[name], gt):.2f}" for name in names)
        examples.append({
            "image": display_image,
            "gt": gt,
            "preds": preds,
            "caption": f"vol {volume}, slice {slice_idx}\nDice {scores}",
        })
    return examples


def reproducibility_section(df_all, models, args):
    """
    What this run depended on, written next to the numbers it produced.

    Nothing in here may vary between two runs on the same machine - no clock, no
    hostname, no path - because two runs of the same command are supposed to be
    byte-identical, and a timestamp would defeat the check that proves it. The
    elapsed time still goes to stdout, just not into the file.
    """
    n_slices = len(df_all[df_all["model"] == models[0].name])
    scope = "the whole test split"
    if args.test_percent is not None and args.test_percent < 100:
        scope = f"**{args.test_percent}% of the test split - NOT the reported result**"
    elif args.max_test_slices is not None:
        scope = f"capped at {args.max_test_slices} slices - NOT the reported result"

    lines = ["\n## Reproducibility\n\n",
             f"- run: seed {args.seed}, central slices "
             f"{args.slice_range[0]}-{args.slice_range[1]}, split by volume "
             f"{'/'.join(str(int(100 * f)) for f in DEFAULT_FRACTIONS)}\n",
             f"- evaluated on: {n_slices} slices, {scope}\n"]

    for model in models:
        device = getattr(model, "device", None)
        where = f"`{args.device}` -> `{device}`" if device is not None else "cpu (scikit-learn)"
        info = getattr(model, "checkpoint_info_", None)
        if info:
            lines.append(f"- {model.name}: epoch {info['epoch']}, val Dice "
                         f"{info['val_dice']:.4f}, threshold {model.threshold:.2f}, "
                         f"trained with seed {info['seed']} - device {where}\n")
        else:
            lines.append(f"- {model.name}: shipped calibration, device {where}\n")
        for item in getattr(model, "split_mismatches_", []) or []:
            lines.append(f"  - **WARNING: this run uses {item}, so {model.name} was not "
                         f"held out from this split and its scores are inflated**\n")

    lines.append("- versions: "
                 + ", ".join(f"{k} {v}" for k, v in environment_report()) + "\n")
    lines.append("\nTwo runs of this command on this machine are byte-identical, figures\n"
                 "included. The device matters: the same weights on cpu and on mps do not\n"
                 "agree to the last bit, so another backend will not reproduce the final\n"
                 "decimal. The baseline is scikit-learn and never touches the device.\n")
    return lines


def write_report(df_tumor, df_all, models, args):
    """Tables + figures. Everything the project asks to report."""
    results_layout.prepare(args.out)
    names = [m.name for m in models]

    table_tumor, _ = em.summarize(df_tumor, REPORTED_METRICS)
    table_all, _ = em.summarize(df_all, REPORTED_METRICS)

    print("\nTumor-bearing test slices (main result):")
    print(table_tumor.to_string())
    print("\nAll central test slices (empty ground truth counts as correct if nothing was predicted):")
    print(table_all.to_string())

    lines = ["# Results\n",
             f"\nSlice rule: central slices {args.slice_range[0]}-{args.slice_range[1]}, "
             f"seed {args.seed}, split by volume.\n",
             "\n## Tumor-bearing test slices (main result)\n\n",
             table_tumor.to_markdown(),
             "\n\n## All central test slices\n\n",
             table_all.to_markdown(),
             "\n"]
    lines += reproducibility_section(df_all, models, args)
    results_layout.path(args.out, "summary.md").write_text("".join(lines))

    for metric in ["dice", "iou"]:
        # one box per model, all side by side (plot_box already handles N models)
        em.plot_box(df_tumor, metric, results_layout.path(args.out, f"box_{metric}.png"),
                    title=f"{em.metric_label(metric)} on tumor-bearing test slices")
        # scatter is pairwise: plot every other model against the first, which is
        # the reference (the GMM baseline when it is in the run). Two models give
        # exactly one scatter_<metric>.png, which is the one the report uses; a
        # run with more models names the extras, so they land in numbers/.
        reference = names[0]
        for other in names[1:]:
            suffix = "" if len(names) == 2 else f"_{_slug(other)}_vs_{_slug(reference)}"
            em.plot_scatter(df_tumor, metric, reference, other,
                            results_layout.path(args.out, f"scatter_{metric}{suffix}.png"))


def save_preprocessing_figure(test_index, preprocessor, args):
    """Show one slice channel by channel, before and after the pre-processing."""
    tumor_slices = test_index[test_index["has_tumor"]]
    if len(tumor_slices) == 0:
        return
    row = tumor_slices.iloc[len(tumor_slices) // 2]      # just a typical tumor slice

    raw, gt = load_slice(row["path"])
    processed, ctx = preprocessor(raw)
    em.plot_channels_before_after(
        raw, processed, ctx, gt,
        results_layout.path(args.out, "preprocessing_example.png"))
    print(f"pre-processing example: volume {row['volume']}, slice {row['slice']}")


def main():
    args = parse_args()
    seed_everything(args.seed)
    make_deterministic(warn_only=True)      # a tripwire, not a fix - see reproducibility.py
    start = time.time()

    splits = build_splits(args)

    # Build the models the user asked for, in order. A reference model (the GMM
    # baseline) is calibrated here - candidate mask on val, hyper-parameters on
    # train - and only then is test touched. A .pt model brings its own pipeline
    # and threshold, both chosen on train/val by train.py. Every model ends
    # up behind the same predict() interface, so any number can run side by side.
    specs = resolve_model_specs(args)
    print(f"\nmodels to evaluate: {[name for name, _ in specs]}")
    models, preprocessor, val_table = build_models(specs, splits, args)
    print(f"\nshared / display pre-processing: {preprocessor}")

    test_index = splits["test"]

    # keep only a percentage of the test slices, if asked (default: all of them)
    if args.test_percent is not None:
        if not 1 <= args.test_percent <= 100:
            raise SystemExit("--test-percent must be an integer in 1..100")
        if args.test_percent < 100:
            keep = max(1, round(len(test_index) * args.test_percent / 100))
            print(f"\nusing {args.test_percent}% of the test set: {keep}/{len(test_index)} slices")
            test_index = test_index.sample(keep, random_state=args.seed)
            test_index = test_index.sort_values(["volume", "slice"]).reset_index(drop=True)

    if args.max_test_slices is not None and len(test_index) > args.max_test_slices:
        test_index = test_index.sample(args.max_test_slices, random_state=args.seed)
        test_index = test_index.sort_values(["volume", "slice"]).reset_index(drop=True)

    print(f"\nevaluating {len(models)} model(s) on {len(test_index)} test slices")
    records = run_models(models, test_index, preprocessor)

    # main table: only slices that really contain a tumor, where Dice/IoU are well defined.
    # second table: every central slice, where an empty prediction on a tumor-free slice
    # is counted as a correct answer (empty_score=1).
    df_all = em.evaluate_dataset(records, REPORTED_METRICS, empty_score=1.0)
    df_tumor = em.evaluate_dataset([r for r in records if r["has_tumor"]], REPORTED_METRICS)

    results_layout.prepare(args.out)
    df_all.to_csv(results_layout.path(args.out, "per_sample_metrics.csv"), index=False)
    if val_table is not None:               # only produced when the GMM was calibrated
        val_table.to_csv(results_layout.path(args.out, "pipeline_selection_val.csv"),
                         index=False)

    write_report(df_tumor, df_all, models, args)
    save_preprocessing_figure(test_index, preprocessor, args)

    examples = pick_examples(df_tumor, models, test_index, preprocessor)
    em.plot_qualitative(examples, results_layout.path(args.out, "qualitative_examples.png"))

    print(f"\nwrote the report figures to {args.out}/{results_layout.FIGS}/ and the tables "
          f"to {args.out}/{results_layout.NUMBERS}/  ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()

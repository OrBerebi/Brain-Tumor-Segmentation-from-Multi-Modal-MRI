"""
MRI Course - Final Project (361.2.6501)
Brain Tumor Segmentation

Or Berebi      - 204327886
Yhonatan Gayer - 316389592

One place that decides where an output file goes.

    results/figs/     the figures the report includes, and nothing else
    results/numbers/  every other output: the tables and summaries, plus the
                      figures that were produced along the way but did not end
                      up in the report

The point of the split is that "what is in the report" becomes a directory
listing instead of something you have to check against `main.tex` by hand.
REPORT_FIGURES below is that check, written down once. A file lands in `figs/`
if and only if it is named there; anything else goes to `numbers/`, whether it
is a table or a figure. So adding a new plot puts it in `numbers/` by default,
and promoting it to the report is a one-line edit here.

Every script in `src/` routes its writes through `path()`, so none of them
decides the layout for itself.
"""

import pathlib

FIGS = "figs"
NUMBERS = "numbers"

# The \includegraphics of report/main.tex, in the order they appear there. Keep
# this in step with the report: it is the only definition of "a report figure".
REPORT_FIGURES = (
    "eda_modalities.png",             # the four modalities on one slice
    "eda_dataset_overview.png",       # dataset-level distributions
    "eda_intensity_histograms.png",   # tumor against healthy tissue, per modality
    "eda_subregion_signature.png",    # mean intensity per sub-region
    "pipeline_baseline.png",          # the baseline pipeline
    "preprocessing_example.png",      # pre-processing on one slice
    "pipeline_unet.png",              # our pipeline
    "box_dice.png",                   # per-slice Dice
    "box_iou.png",                    # per-slice IoU
    "scatter_dice.png",               # baseline against ours, Dice
    "scatter_iou.png",                # baseline against ours, IoU
    "dice_vs_size.png",               # mean Dice by tumor area
    "qualitative_examples.png",       # the four required cases
)


def prepare(results_root):
    """Create both sub-directories and return the root as a Path."""
    root = pathlib.Path(results_root)
    for sub in (FIGS, NUMBERS):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def path(results_root, name):
    """Where `name` belongs: figs/ if the report includes it, numbers/ otherwise."""
    sub = FIGS if name in REPORT_FIGURES else NUMBERS
    return pathlib.Path(results_root) / sub / name

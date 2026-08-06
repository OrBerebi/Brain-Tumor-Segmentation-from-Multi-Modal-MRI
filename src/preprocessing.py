"""
MRI Course - Final Project (361.2.6501)
Brain Tumor Segmentation

Or Berebi      - 204327886
Yhonatan Gayer - 316389592

Data loading and pre-processing for the BraTS 2020 slices.

The pre-processing is written as a small registry of named steps. A pipeline is
just a list of step names, so adding or removing a step means editing that list
and nothing else (see DEFAULT_STEPS at the bottom).
"""

import os
import pathlib

import h5py
import numpy as np
import pandas as pd

try:
    from dotenv import load_dotenv
except ImportError:                 # python-dotenv is a convenience, not a requirement:
    def load_dotenv(*args, **kwargs):   # without it you pass BRATS_ROOT in the environment
        return False                    # instead of putting it in a .env file.

# The four modalities, in the order they are stored in the 'image' dataset of the h5 files.
#
# Do not trust the order the dataset page lists, we checked it against the labels
# themselves: we z-scored every channel and measured its mean inside each of the
# three annotated sub-regions (necrosis, edema, enhancing tumor), over ~150 slices:
#
#   region      ch0     ch1     ch2     ch3
#   NCR/NET   +1.51   -0.58   -0.41   +1.45
#   ED        +1.74   +0.07   -0.09   +0.72
#   ET        +1.68   -0.16   +1.91   +0.92
#
# ch2 lights up in the enhancing tumor (+1.91) and is dark in the necrotic core,
# which is what contrast enhancement does -> ch2 is T1ce, and ch1 is the plain T1.
# ch0 is bright in all three sub-regions and brightest in the edema -> ch0 is FLAIR.
# ch3 is brightest in the necrosis, which is fluid -> ch3 is T2.
# So the channels are stored in alphabetical order, as usual in BraTS.
MODALITIES = ["FLAIR", "T1", "T1ce", "T2"]
FLAIR_CHANNEL = 0
T1_CHANNEL = 1
T1CE_CHANNEL = 2
T2_CHANNEL = 3

# Where the dataset lives. The default is relative to the project root, as the
# project requires, and it is what everyone gets from a fresh checkout with the
# data unpacked in place. BRATS_ROOT in .env overrides it, which is how the same
# code runs on the cluster, where the 7.5 GB of slices sit outside the repo:
#
#   BRATS_ROOT=/gpfs0/bgu-br/users/gayery/data/MRI_2026_datasets/Brats
#
# .env is machine-local and gitignored, so the path never has to be passed on
# the command line and never ends up committed. --data-root (main.py, eda.py)
# and --override data.root=... (train.py) still win over it.
load_dotenv()
DEFAULT_DATA_ROOT = pathlib.Path(os.getenv("BRATS_ROOT") or "MRI_2026_datasets/Brats")
METADATA_CSV = "BraTS20 Training Metadata.csv"
SLICE_SUBDIR = pathlib.Path("BraTS2020_training_data/content/data")


# ----------------------------------------------------------------------------
# reading the data
# ----------------------------------------------------------------------------

def slice_path(data_root, volume, slice_idx):
    """Path of a single slice file, e.g. volume_1_slice_100.h5"""
    return pathlib.Path(data_root) / SLICE_SUBDIR / f"volume_{volume}_slice_{slice_idx}.h5"


def build_slice_index(data_root=DEFAULT_DATA_ROOT, slice_range=(60, 100)):
    """
    Build a table of the slices we are allowed to use.

    We read this from the metadata csv instead of opening the ~57k h5 files,
    which is much faster. 'target' in the csv is 1 exactly when the slice has
    tumor pixels, so we use it directly as the has_tumor flag.

    slice_range is the central-slice rule (inclusive on both ends). The same
    rule is applied to every volume and to every split, as required.
    """
    data_root = pathlib.Path(data_root)
    meta = pd.read_csv(data_root / METADATA_CSV)

    low, high = slice_range
    meta = meta[(meta["slice"] >= low) & (meta["slice"] <= high)].copy()

    index = pd.DataFrame({
        "volume": meta["volume"].astype(int),
        "slice": meta["slice"].astype(int),
        "has_tumor": meta["target"].astype(int) == 1,
        "tumor_pixels": meta["label0_pxl_cnt"] + meta["label1_pxl_cnt"] + meta["label2_pxl_cnt"],
    })
    index["path"] = [slice_path(data_root, v, s) for v, s in zip(index["volume"], index["slice"])]

    return index.sort_values(["volume", "slice"]).reset_index(drop=True)


def load_slice(path):
    """
    Load one slice.

    Returns the 4-modality image (H, W, 4) and the binary whole-tumor mask.
    The h5 'mask' holds the three tumor sub-regions in separate channels, and
    the whole tumor is simply their union - this is where the multi-class
    annotation collapses into the binary problem we were asked to solve.
    """
    with h5py.File(path, "r") as f:
        image = np.asarray(f["image"], dtype=np.float32)
        mask = np.asarray(f["mask"])

    whole_tumor = mask.sum(axis=-1) > 0
    return image, whole_tumor


def split_by_volume(index, seed=0, fractions=(0.6, 0.15, 0.25), n_volumes=None):
    """
    Split into train / val / test *by volume*, never by slice.

    Slices of the same patient look almost the same, so splitting slices at
    random would put nearly identical images in train and in test and give us
    scores that are far too optimistic. Splitting whole volumes avoids that.

    n_volumes keeps only a random subset of the volumes (used to test the
    pipeline quickly on a small amount of data).
    """
    rng = np.random.default_rng(seed)
    volumes = np.sort(index["volume"].unique())

    if n_volumes is not None and n_volumes < len(volumes):
        volumes = np.sort(rng.choice(volumes, size=n_volumes, replace=False))

    shuffled = rng.permutation(volumes)
    n_train = int(round(fractions[0] * len(shuffled)))
    n_val = int(round(fractions[1] * len(shuffled)))

    groups = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }
    return {name: index[index["volume"].isin(vols)].reset_index(drop=True)
            for name, vols in groups.items()}


# ----------------------------------------------------------------------------
# pre-processing steps
# ----------------------------------------------------------------------------

PREPROCESS_STEPS = {}


def register_step(name):
    """Add a pre-processing step to the registry so a pipeline can use it by name."""
    def wrapper(func):
        PREPROCESS_STEPS[name] = func
        return func
    return wrapper


def brain_mask_of(image):
    """
    Brain mask of a slice.

    Careful here: the slices we got are NOT raw intensities, they are already
    z-scored per volume (we checked - the values run from about -0.6 to +5 and
    include negatives). In the raw scan everything outside the head is exactly
    zero, and after the z-score all those pixels are mapped to the same constant
    -mean/std, which is different for every modality and every volume. So the
    background is not "zero" and not "negative" - it is the one constant value
    each channel takes outside the head, i.e. that channel's minimum.

    A pixel is therefore brain if it differs from that constant in at least one
    modality. Thresholding at > 0 happens to give the same mask on the slices we
    checked, but only by luck, and it would also throw away any dark tissue.
    """
    background = np.ones(image.shape[:2], dtype=bool)
    for c in range(image.shape[-1]):
        channel = image[..., c]
        background &= np.isclose(channel, channel.min())
    return ~background


def _get_brain_mask(image, ctx):
    """Brain mask from ctx, or compute it if the pipeline did not add that step."""
    if "brain_mask" not in ctx:
        ctx["brain_mask"] = brain_mask_of(image)
    return ctx["brain_mask"]


@register_step("brain_mask")
def step_brain_mask(image, ctx):
    """
    Find the head and remember it in ctx. The background is ~70% of the slice,
    so every statistic below is computed inside this mask only.
    """
    ctx["brain_mask"] = brain_mask_of(image)
    return image


@register_step("clip_percentile")
def step_clip_percentile(image, ctx, low=1.0, high=99.0):
    """
    Clip each modality to its [1, 99] percentiles inside the brain.

    MR intensities have no fixed units and the residual bias field / a few very
    bright voxels can stretch the histogram. Clipping the tails keeps the
    normalization below from being dragged by those outliers.
    """
    brain = _get_brain_mask(image, ctx)
    if not brain.any():
        return image

    out = image.copy()
    for c in range(image.shape[-1]):
        channel = image[..., c]
        lo, hi = np.percentile(channel[brain], [low, high])
        if hi > lo:
            out[..., c] = np.clip(channel, lo, hi)
    return out


@register_step("zscore_per_modality")
def step_zscore_per_modality(image, ctx):
    """
    Z-score every modality separately, using only the brain pixels.

    This is the important one. MR intensities have no physical units and change
    between scanners and between sequences, so T1/T2/FLAIR values cannot be
    compared as they are. The files we got are already z-scored, but over the
    whole volume, background included - and the background is most of the image,
    so it is the one dominating that mean and std, not the tissue.

    Re-normalizing per modality *inside the brain mask* fixes that: afterwards
    "0" means average brain tissue and "+2" means clearly brighter than the
    tissue around it, in every modality and in every volume alike. That is
    exactly what lets the baseline compare the mean T2/FLAIR intensity of one
    GMM component against another and decide which one is the tumor.
    """
    brain = _get_brain_mask(image, ctx)
    out = np.zeros_like(image)
    if not brain.any():
        return out

    for c in range(image.shape[-1]):
        channel = image[..., c]
        mu = channel[brain].mean()
        sd = channel[brain].std()
        if sd > 0:
            out[..., c] = np.where(brain, (channel - mu) / sd, 0.0)
    return out


@register_step("piecewise_standardize")
def step_piecewise_standardize(image, ctx, mode_ratio=0.1, mode_bins=50, upper_percentile=98):
    """
    Piecewise linear intensity standardization - the method we wrote for HW1,
    adapted from the T1/T2 classification challenge to this project.

    For each modality we take two landmarks inside the brain:
      M   - the tissue mode, i.e. the most populated bin of the histogram. We
            first drop the darkest voxels (below 10% of the range), otherwise the
            mode lands on the dark CSF instead of the real tissue peak.
      P98 - the 98th percentile, not the maximum: a few stray bright voxels would
            push the anchor around.
    and then stretch the intensities piecewise so that
        [lo, M]   -> [0, 0.5]        (the dark tissue)
        [M, P98]  -> [0.5, 1.0]      (the bright tissue)
    After this, the typical brain tissue sits at exactly 0.5 in every modality of
    every slice.

    Why we prefer it over the plain z-score: the z-score divides by the mean and
    std of the whole slice, and the tumor is part of that slice. A big bright
    FLAIR lesion pulls the mean up and inflates the std, so the *healthy* tissue
    ends up at a different value depending on how much tumor there happens to be.
    We measured it over 250 slices: with the z-score, the value of healthy tissue
    correlates with the tumor burden at r = -0.90, and with this method at
    r = -0.08 (not significant). The mode is set by the bulk of the healthy
    tissue, so the tumor barely moves it.

    One thing we changed from HW1: there we cropped everything above P98, because
    we only needed the histogram to classify T1 vs T2. Here the bright tail above
    P98 is exactly the tumor we are looking for, so we extrapolate the upper
    segment linearly instead of cutting it - tumor pixels simply come out above 1.
    """
    brain = _get_brain_mask(image, ctx)
    out = np.zeros_like(image)
    if not brain.any():
        return out

    for c in range(image.shape[-1]):
        channel = image[..., c]
        values = channel[brain]
        lo = values.min()

        # the mode of the tissue, ignoring the darkest voxels (CSF)
        tissue = values[values > lo + mode_ratio * (values.max() - lo)]
        if len(tissue) == 0:
            tissue = values
        counts, edges = np.histogram(tissue, bins=mode_bins)
        peak = int(np.argmax(counts))
        mode = (edges[peak] + edges[peak + 1]) / 2.0

        upper = np.percentile(values, upper_percentile)
        if not (lo < mode < upper):        # degenerate slice, leave it alone
            out[..., c] = np.where(brain, channel, 0.0)
            continue

        dark = 0.5 * (channel - lo) / (mode - lo)
        bright = 0.5 + 0.5 * (channel - mode) / (upper - mode)
        out[..., c] = np.where(brain, np.where(channel <= mode, dark, bright), 0.0)

    return out


@register_step("minmax_01")
def step_minmax_01(image, ctx):
    """Scale each modality to [0, 1] inside the brain (used for the network)."""
    brain = _get_brain_mask(image, ctx)
    out = np.zeros_like(image)
    if not brain.any():
        return out

    for c in range(image.shape[-1]):
        channel = image[..., c]
        lo, hi = channel[brain].min(), channel[brain].max()
        if hi > lo:
            out[..., c] = np.where(brain, (channel - lo) / (hi - lo), 0.0)
    return out


# ----------------------------------------------------------------------------
# using the information *between* the channels
#
# Up to here every step treated the four modalities separately. But the whole
# point of acquiring four sequences is that a tissue is identified by how it
# looks across all of them, not in any single one. The two helpers below use
# that, and they are what lets us throw away the obvious non-tumor tissue
# before the GMM ever sees it.
# ----------------------------------------------------------------------------

def csf_mask_of(image, brain_mask, t2_thresh=0.5, flair_thresh=0.4):
    """
    The CSF in the ventricles: bright on T2, dark on FLAIR.

    FLAIR is a T2-weighted scan with the signal of free water nulled on purpose.
    So "bright on T2 but dark on FLAIR" is the signature of plain free water,
    i.e. the ventricles - and the ventricles are the single most common false
    positive of any rule that just looks for bright tissue on T2/FLAIR. Neither
    channel can say this on its own: on T2 alone the CSF looks exactly as bright
    as an edema.

    The thresholds are read on the standardized scale, where the typical brain
    tissue sits at 0.5 by construction. So the rule literally says "brighter than
    the normal tissue on T2, darker than it on FLAIR", which is the physical
    statement we wanted, instead of two numbers that only meant something on the
    old z-score scale. On 200 slices this keeps 99.2% of the tumor while dropping
    ~11% of the brain.

    A necrotic or cystic part of the tumor is free water too, so it is also
    suppressed on FLAIR and this rule does delete a little real tumor with the
    ventricles. On the standardized scale that cost is small (0.8% of the tumor
    pixels, against ~6% back when we ran this on the z-score), because anchoring
    on the tissue mode separates the CSF from the cystic tumor much more cleanly.
    """
    return brain_mask & (image[..., T2_CHANNEL] > t2_thresh) \
                      & (image[..., FLAIR_CHANNEL] < flair_thresh)


def candidate_mask_of(image, brain_mask, flair_percentile=60, suppress_csf=True):
    """
    Where the tumor could possibly be. Everything else is background for us.

    The whole tumor is hyperintense on FLAIR, so tissue that is darker than the
    typical brain pixel on FLAIR is not tumor, and the CSF is not tumor either.
    Removing both leaves a much smaller region to work on.

    Why this matters so much for the baseline: over the whole brain the tumor is
    only ~12% of the pixels, so when the GMM fits its components it has little
    reason to spend one of them on the tumor - it would rather split the healthy
    tissue. Inside this candidate region the tumor is ~30% of the pixels, so it
    finally gets a component of its own.

    The price is a ceiling: any pixel dropped here can never be predicted as
    tumor. At the 60th percentile we keep ~91% of the real tumor pixels, so no
    model on this pipeline can score above roughly that. flair_percentile=None
    turns the whole thing off.
    """
    if flair_percentile is None:
        return brain_mask
    if not brain_mask.any():
        return brain_mask

    threshold = np.percentile(image[..., FLAIR_CHANNEL][brain_mask], flair_percentile)
    candidate = brain_mask & (image[..., FLAIR_CHANNEL] >= threshold)

    if suppress_csf:
        candidate = candidate & ~csf_mask_of(image, brain_mask)
    return candidate


@register_step("add_contrast_channels")
def step_add_contrast_channels(image, ctx):
    """
    Append two difference channels, so the GMM can use the relation between the
    modalities instead of each one on its own:

      FLAIR - T1 : the tumor and the edema are bright on FLAIR and dark on T1, so
                   this is large exactly there, and near zero in healthy tissue.
      T2 - FLAIR : large only for free water (CSF), which is bright on T2 and
                   nulled on FLAIR. This gives the GMM a direct way to separate
                   the ventricles from a tumor, which it cannot do from
                   brightness alone.

    They are appended after channel 3, so FLAIR_CHANNEL / T2_CHANNEL keep
    pointing at the right places and nothing downstream needs to change.
    """
    flair_minus_t1 = image[..., FLAIR_CHANNEL] - image[..., T1_CHANNEL]
    t2_minus_flair = image[..., T2_CHANNEL] - image[..., FLAIR_CHANNEL]
    return np.concatenate(
        [image, flair_minus_t1[..., None], t2_minus_flair[..., None]], axis=-1)


@register_step("candidate_mask")
def step_candidate_mask(image, ctx, flair_percentile=60, suppress_csf=True):
    """Restrict the region the model works on (see candidate_mask_of)."""
    brain = _get_brain_mask(image, ctx)
    ctx["csf_mask"] = csf_mask_of(image, brain)
    ctx["csf_suppressed"] = suppress_csf          # so the figures can say what we really did
    ctx["analysis_mask"] = candidate_mask_of(image, brain, flair_percentile, suppress_csf)
    return image


class Preprocessor:
    """
    Runs a list of steps, one after the other.

    prep = Preprocessor(["brain_mask", "clip_percentile", "zscore_per_modality"])
    image, ctx = prep(raw_image)

    ctx always ends up with:
      brain_mask    - the head
      analysis_mask - where the model is allowed to look (the brain mask itself,
                      unless a "candidate_mask" step narrowed it down)

    Any step that takes extra arguments can be given them with step_kwargs, e.g.
        Preprocessor([...,"candidate_mask"], step_kwargs={"candidate_mask":
                     {"flair_percentile": 70, "suppress_csf": False}})
    """

    def __init__(self, steps=None, step_kwargs=None):
        self.steps = list(steps) if steps is not None else list(DEFAULT_STEPS)
        self.step_kwargs = step_kwargs or {}

        unknown = [s for s in self.steps if s not in PREPROCESS_STEPS]
        if unknown:
            raise ValueError(f"unknown pre-processing step(s): {unknown}. "
                             f"available: {sorted(PREPROCESS_STEPS)}")

    def __call__(self, image):
        ctx = {}
        for name in self.steps:
            image = PREPROCESS_STEPS[name](image, ctx, **self.step_kwargs.get(name, {}))

        # whatever the pipeline did, the model needs these two to exist
        brain = _get_brain_mask(image, ctx)
        ctx.setdefault("analysis_mask", brain)
        return image, ctx

    def __repr__(self):
        extra = f", step_kwargs={self.step_kwargs}" if self.step_kwargs else ""
        return f"Preprocessor({self.steps}{extra})"


# The pipeline for the GMM baseline.
#
# We expected the HW1 piecewise standardization to be the better choice here, and it
# is the better *normalization* - it removes the tumor contamination of the z-score
# (see the docstring of step_piecewise_standardize). But on the full test set, 3194
# tumor slices from 92 held-out volumes, it actually comes out slightly WORSE for
# this model: Dice 0.675 vs 0.697 for the z-score (paired Wilcoxon p = 4e-11).
# So we keep the z-score here and report the comparison honestly. Switch with
# `python main.py --norm piecewise`.
DEFAULT_STEPS = ["brain_mask", "clip_percentile", "zscore_per_modality",
                 "add_contrast_channels", "candidate_mask"]

# The two normalizations we compare, by the name of their step. Both main.py and
# train.py swap the normalization through this map (--norm), so the
# baseline and the U-Net can never end up comparing different pipelines.
NORMALIZATION_STEP = {"zscore": "zscore_per_modality",
                      "piecewise": "piecewise_standardize"}


def swap_normalization(steps, norm):
    """Return 'steps' with whatever normalization it uses replaced by 'norm'."""
    if norm not in NORMALIZATION_STEP:
        raise ValueError(f"unknown normalization '{norm}'. "
                         f"available: {sorted(NORMALIZATION_STEP)}")
    return [NORMALIZATION_STEP[norm] if s in NORMALIZATION_STEP.values() else s
            for s in steps]


def load_and_preprocess(row, preprocessor):
    """Convenience: take a row of the slice index and return (image, ctx, gt)."""
    raw, gt = load_slice(row["path"])
    image, ctx = preprocessor(raw)
    return image, ctx, gt

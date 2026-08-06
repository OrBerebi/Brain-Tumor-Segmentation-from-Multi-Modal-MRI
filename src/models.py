"""
MRI Course - Final Project (361.2.6501)
Brain Tumor Segmentation

Or Berebi      - 204327886
Yhonatan Gayer - 316389592

Segmentation models. Both models live here behind the same fit() / predict()
interface, so main.py runs them with exactly the same code:

  GMMTumorSegmenter  - the classical baseline (no learning, no labels)
  UNetTumorSegmenter - our model, a U-Net. The weights are produced by
                       train.py and loaded here from a checkpoint.
"""

import pathlib

import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage.morphology import binary_closing, binary_opening, disk, remove_small_objects
from skimage.measure import label as connected_components
from sklearn.mixture import GaussianMixture

from evaluation_metrics import dice
from preprocessing import (FLAIR_CHANNEL, T2_CHANNEL, Preprocessor,
                           load_and_preprocess)

# torch is only needed for our model. The baseline has to keep running on a
# machine where torch is not installed, so the import is guarded and the error
# is raised only if somebody actually asks for the network.
try:
    import torch
    import torch.nn as nn
    _TORCH_OK = True
except ImportError:                                   # pragma: no cover
    torch, nn, _TORCH_OK = None, None, False

_Module = nn.Module if _TORCH_OK else object


def _require_torch():
    if not _TORCH_OK:
        raise ImportError(
            "PyTorch is needed for the U-Net but is not installed. "
            "Run 'conda env create -f environment.yml' or 'pip install torch'. "
            "The GMM baseline runs without it.")


class BaseSegmenter:
    """Every model we compare implements these two methods."""

    name = "base"

    def fit(self, index, preprocessor):
        return self

    def predict(self, image, ctx):
        """
        ctx is the dict the pre-processing returned. The model works inside
        ctx["analysis_mask"] (the pixels it is allowed to look at) and may never
        predict anything outside ctx["brain_mask"].
        """
        raise NotImplementedError


def clean_mask(mask, min_area=50, keep_largest=False, open_radius=1, close_radius=2,
               bounds=None):
    """
    Morphological clean-up of a mask.

    A GMM labels every pixel on its own and knows nothing about space, so its
    output is full of isolated specks and small holes. Opening removes the
    specks, closing plus hole-filling makes the lesion a solid blob, and
    remove_small_objects drops the leftover islands that are far too small to be
    a tumor.

    Note that closing and hole-filling can hand back pixels that the candidate
    mask had thrown away, and that is on purpose: the necrotic / cystic middle of
    a tumor is fluid, so it is dark on FLAIR and the candidate mask drops it, but
    it sits inside the lesion and filling the holes puts it back. This is what
    lets us keep a tight candidate mask without losing the core of the tumor.

    'bounds' is the hard limit (the brain mask): whatever the morphology does, we
    can never call a pixel outside the head a tumor.
    """
    if not mask.any():
        return mask

    if open_radius > 0:
        mask = binary_opening(mask, disk(open_radius))
    if close_radius > 0:
        mask = binary_closing(mask, disk(close_radius))

    mask = binary_fill_holes(mask)

    if bounds is not None:
        mask = mask & bounds

    if min_area > 0:
        mask = remove_small_objects(mask, min_size=min_area)

    if keep_largest and mask.any():
        labels = connected_components(mask)
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0                                  # background
        mask = labels == sizes.argmax()

    return mask


class GMMTumorSegmenter(BaseSegmenter):
    """
    Baseline: a Gaussian Mixture Model on the intensities, fitted per slice.

    The physical idea:
      The whole tumor (the core together with the edema around it) holds much
      more free water than healthy white matter, which makes it bright on T2.
      FLAIR is a T2-weighted sequence with the CSF signal nulled, so the bright
      region that survives on FLAIR is essentially the lesion and not the
      ventricles. So the tumor is not some arbitrary cluster - it is the cluster
      that sits high on T2 and on FLAIR.

    So we do not need any labels to find it:
      1. keep only the brain pixels (the background is ~85% of the slice and
         would otherwise swallow one whole component),
      2. give each pixel its 4 modality intensities as a feature vector and fit
         a GMM with K components (the same idea as assignment 3, but in 4D
         instead of 1D),
      3. rank the components by their mean T2/FLAIR intensity and call the top
         one(s) tumor. This is the automatic version of "sort the components by
         their mean and read off which tissue each one is",
      4. clean the result with morphology.

    The model is unsupervised - it is re-fitted on each slice separately and
    never sees an annotation. fit() only uses the training split to choose the
    hyper-parameters (K, how many components are tumor, min_area), which are
    then frozen for the test split.
    """

    name = "GMM baseline"

    # How to turn the mean intensities of a component into a "how much does this
    # look like tumor" score. All three only look at FLAIR and T2, which are the
    # two sequences where the whole tumor is bright.
    #   flair : FLAIR alone - the classic whole-tumor sequence
    #   mean  : average of FLAIR and T2 - lets a slightly-less-bright FLAIR be
    #           rescued by a bright T2
    #   min   : bright on BOTH - the strictest rule, it refuses to take a
    #           component that is bright on T2 only (that would be the CSF in the
    #           ventricles, which FLAIR is designed to suppress)
    SCORE_RULES = {
        "flair": lambda means: means[:, FLAIR_CHANNEL],
        "mean": lambda means: means[:, [FLAIR_CHANNEL, T2_CHANNEL]].mean(axis=1),
        "min": lambda means: means[:, [FLAIR_CHANNEL, T2_CHANNEL]].min(axis=1),
    }

    def __init__(self, n_components=4, n_tumor_components=1, min_area=50,
                 score_rule="mean", keep_largest=False, seed=0):
        self.n_components = n_components
        self.n_tumor_components = n_tumor_components
        self.min_area = min_area
        self.score_rule = score_rule
        self.keep_largest = keep_largest
        self.seed = seed

    # -- the two internal pieces, kept apart so fit() can reuse them ----------

    def _fit_gmm(self, image, analysis_mask, n_components):
        """Fit the GMM on the pixels we are allowed to look at, return (labels, means)."""
        features = image[analysis_mask]            # (n_pixels, n_channels)
        if len(features) < n_components * 10:
            return None, None

        gmm = GaussianMixture(n_components=n_components, covariance_type="full",
                              random_state=self.seed, reg_covar=1e-4)
        labels = gmm.fit_predict(features)
        return labels, gmm.means_

    def _tumor_components(self, means, n_tumor_components, score_rule=None):
        """The components that look most like tumor (highest FLAIR/T2 score)."""
        score = self.SCORE_RULES[score_rule or self.score_rule](means)
        return np.argsort(score)[::-1][:n_tumor_components]

    def _mask_from_labels(self, labels, analysis_mask, tumor_components):
        mask = np.zeros(analysis_mask.shape, dtype=bool)
        mask[analysis_mask] = np.isin(labels, tumor_components)
        return mask

    # -- interface ------------------------------------------------------------

    def predict(self, image, ctx):
        analysis_mask = ctx["analysis_mask"]
        brain_mask = ctx.get("brain_mask", analysis_mask)

        if not analysis_mask.any():
            return np.zeros(analysis_mask.shape, dtype=bool)

        labels, means = self._fit_gmm(image, analysis_mask, self.n_components)
        if labels is None:
            return np.zeros(analysis_mask.shape, dtype=bool)

        tumor_components = self._tumor_components(means, self.n_tumor_components)
        mask = self._mask_from_labels(labels, analysis_mask, tumor_components)
        return clean_mask(mask, min_area=self.min_area, keep_largest=self.keep_largest,
                          bounds=brain_mask)

    def fit(self, index, preprocessor, n_components_grid=(3, 4, 5, 6),
            n_tumor_grid=(1, 2), score_rule_grid=("flair", "mean", "min"),
            min_area_grid=(0, 50, 150), max_slices=40, verbose=True):
        """
        Choose K, the scoring rule, how many components are tumor, and min_area,
        on the TRAINING split only, by taking the combination with the best mean
        Dice. The chosen values are then frozen and used for the test split.

        We only look at slices that contain a tumor here, because a slice with
        no tumor tells us nothing about which component is the tumor one.
        To keep this fast we fit each GMM once per (slice, K) and re-use it for
        all the other hyper-parameters, which cost nothing after the fit.
        """
        tumor_slices = index[index["has_tumor"]]
        if len(tumor_slices) == 0:
            return self

        rng = np.random.default_rng(self.seed)
        take = min(max_slices, len(tumor_slices))
        chosen = tumor_slices.iloc[rng.choice(len(tumor_slices), size=take, replace=False)]

        samples = []
        for _, row in chosen.iterrows():
            image, ctx, gt = load_and_preprocess(row, preprocessor)
            samples.append((image, ctx["analysis_mask"], ctx["brain_mask"], gt))

        scores = {}
        for n_components in n_components_grid:
            fits = [(self._fit_gmm(img, region, n_components), region, brain, gt)
                    for img, region, brain, gt in samples]

            for score_rule in score_rule_grid:
                for n_tumor in n_tumor_grid:
                    if n_tumor >= n_components:
                        continue
                    for min_area in min_area_grid:
                        dices = []
                        for (labels, means), region, brain, gt in fits:
                            if labels is None:
                                dices.append(0.0)
                                continue
                            components = self._tumor_components(means, n_tumor, score_rule)
                            mask = self._mask_from_labels(labels, region, components)
                            mask = clean_mask(mask, min_area=min_area,
                                              keep_largest=self.keep_largest, bounds=brain)
                            dices.append(dice(mask, gt, empty_score=0.0))
                        key = (n_components, n_tumor, score_rule, min_area)
                        scores[key] = float(np.mean(dices))

        best = max(scores, key=scores.get)
        (self.n_components, self.n_tumor_components,
         self.score_rule, self.min_area) = best

        if verbose:
            print(f"  calibrated on {take} training slices -> K={self.n_components}, "
                  f"tumor components={self.n_tumor_components}, rule='{self.score_rule}', "
                  f"min_area={self.min_area} (train Dice={scores[best]:.3f})")
        self.calibration_scores_ = scores
        return self


# ----------------------------------------------------------------------------
# our model: a U-Net
# ----------------------------------------------------------------------------
#
# Why a U-Net and not a plain CNN: the baseline decides on every pixel on its own
# from its intensities, which is why it needs the candidate mask, the contrast
# channels and the morphology to clean up afterwards - all of it hand-made. A
# U-Net gets the context for free: the encoder sees a growing neighbourhood
# (where in the brain are we, is this the ventricle or a lesion) and the skip
# connections bring the fine detail back so the boundary stays sharp. That is
# exactly the trade-off segmentation needs, and it is why the tumor here can be
# recognised by its shape and its surroundings, not only by being bright.


class DoubleConv(_Module):
    """(conv 3x3 -> BN -> ReLU) x 2, the block the whole U-Net is built from.

    padding=1 keeps the spatial size, so a 240x240 slice comes out 240x240 and
    the skip connections can be concatenated without cropping anything.
    BatchNorm matters here because the input is z-scored per slice, so the
    statistics still move a little from slice to slice.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(_Module):
    """
    The standard U-Net (Ronneberger et al., 2015), 2D, one slice at a time.

    depth=4, base_channels=32 gives 32 / 64 / 128 / 256 on the way down, a 512
    bottleneck and the mirror image on the way up: about 7.8M parameters. 240 is
    divisible by 2^4, so nothing has to be padded or cropped.

    The output is ONE channel of raw logits (no sigmoid): the task is binary
    whole-tumor vs background, and the loss in train.py is
    BCEWithLogitsLoss, which wants logits.
    """

    def __init__(self, in_channels=4, out_channels=1, base_channels=32, depth=4,
                 dropout=0.0):
        _require_torch()
        super().__init__()
        self.hparams = dict(in_channels=in_channels, out_channels=out_channels,
                            base_channels=base_channels, depth=depth, dropout=dropout)

        widths = [base_channels * 2 ** i for i in range(depth)]     # 32, 64, 128, 256

        self.downs = nn.ModuleList()
        channels = in_channels
        for width in widths:
            self.downs.append(DoubleConv(channels, width))
            channels = width
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(widths[-1], widths[-1] * 2)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        self.ups = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        for width in reversed(widths):
            self.ups.append(nn.ConvTranspose2d(width * 2, width, kernel_size=2, stride=2))
            self.up_convs.append(DoubleConv(width * 2, width))       # width (skip) + width (up)

        self.head = nn.Conv2d(widths[0], out_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.dropout(self.bottleneck(x))

        for up, conv, skip in zip(self.ups, self.up_convs, reversed(skips)):
            x = up(x)
            x = torch.cat([skip, x], dim=1)
            x = conv(x)

        return self.head(x)


# Same idea as the metric and pre-processing registries: --model picks a name
# from here, so adding an architecture is one line and no other file changes.
MODEL_REGISTRY = {"unet": UNet}


def build_model(model_cfg):
    """Build the network described by the 'model' section of the config."""
    _require_torch()
    name = model_cfg["name"]
    if name not in MODEL_REGISTRY:
        raise ValueError(f"unknown model '{name}'. available: {sorted(MODEL_REGISTRY)}")

    kwargs = {k: v for k, v in dict(model_cfg).items() if k != "name"}
    return MODEL_REGISTRY[name](**kwargs)


def resolve_device(device="auto"):
    """'auto' -> the best device this machine has. Apple silicon exposes 'mps'."""
    _require_torch()
    if device != "auto":
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class UNetTumorSegmenter(BaseSegmenter):
    """
    Our model, wrapped in the same interface as the baseline so that main.py can
    run the two side by side without knowing which is which.

    The training itself lives in train.py; this class only loads a
    checkpoint and predicts. It also carries its OWN pre-processor (the pipeline
    the network was trained with, stored in the checkpoint), because the two
    models do not want the same input: the GMM needs the candidate mask, the
    U-Net has to see the whole brain.
    """

    name = "U-Net"

    def __init__(self, net, preprocessor, threshold=0.5, device="auto"):
        _require_torch()
        self.device = resolve_device(device)
        self.net = net.to(self.device).eval()
        self.preprocessor = preprocessor
        self.threshold = float(threshold)

    @classmethod
    def from_checkpoint(cls, path, device="auto"):
        """
        Rebuild the model exactly as it was trained: the architecture, the
        weights, the decision threshold chosen on the validation split, and the
        pre-processing pipeline that produced its inputs. Everything comes from
        the checkpoint, so there is no way for main.py and train.py to
        disagree about any of it.
        """
        _require_torch()
        checkpoint = torch.load(pathlib.Path(path), map_location="cpu")
        config = checkpoint["config"]

        net = build_model(config["model"])
        net.load_state_dict(checkpoint["state_dict"])

        preprocessor = Preprocessor(config["data"]["steps"])
        model = cls(net, preprocessor, threshold=checkpoint.get("threshold", 0.5),
                    device=device)
        # Also carry how the split that trained this network was drawn. Evaluating
        # it against a split drawn any other way is not a held-out result, and
        # run_comparison.py refuses to report one silently - see check_split_matches.
        model.checkpoint_info_ = {k: checkpoint.get(k) for k in ("epoch", "val_dice")}
        model.checkpoint_info_.update(
            seed=config.get("seed"),
            fractions=config["data"].get("fractions"),
            slice_range=config["data"].get("slice_range"))
        return model

    def predict(self, image, ctx):
        """
        image is (H, W, C) as it comes out of the pre-processing; the network
        wants (1, C, H, W). The output is thresholded and then clamped to the
        brain mask, the same guarantee the baseline gives: nothing outside the
        head can ever be called tumor.

        No morphological clean-up here on purpose. The GMM needs it because it
        labels every pixel independently; the U-Net already produces connected,
        smooth regions, and that difference is itself a result worth reporting.
        """
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        tensor = tensor.unsqueeze(0).float().to(self.device)

        with torch.no_grad():
            probability = torch.sigmoid(self.net(tensor))[0, 0].cpu().numpy()

        mask = probability >= self.threshold
        brain_mask = ctx.get("brain_mask")
        if brain_mask is not None:
            mask &= brain_mask
        return mask

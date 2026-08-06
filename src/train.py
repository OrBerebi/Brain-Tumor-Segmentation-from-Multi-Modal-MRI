"""
MRI Course - Final Project (361.2.6501)
Brain Tumor Segmentation

Or Berebi      - 204327886
Yhonatan Gayer - 316389592

Training entry point for our model (the U-Net). Everything it does is described
by a single config file, configs/train.yaml; the command line only overrides
fields of that config, so a run is always reproducible from the config that is
written next to the checkpoint.

    python train.py --config-path configs/train.yaml --model unet
    python train.py --config-path configs/train.yaml --n-volumes 12 --epochs 2
    python train.py --config-path configs/train.yaml --norm piecewise \
                    --run-name unet_piecewise_lr3e-4_wd1e-5
    python train.py --config-path configs/train.yaml \
                    --override train.lr=3e-4 model.base_channels=16

Name a run after the things that distinguish it, normalization first, since the
z-score / piecewise comparison is the one the report turns on:
runs/unet_<norm>_lr<lr>_wd<wd>/.

The script trains and writes runs/<run_name>/{best.pt,last.pt,history.csv,
curves.png,config.yaml}. It never touches the test split - main.py is the single
place where test is evaluated:

    python main.py --out results_final \
      --model-name "GMM baseline" --model-path gmm \
      --model-name "U-Net"        --model-path runs/unet_zscore_lr3e-4_wd1e-5/best.pt
"""

import argparse
import os
import pathlib
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from dotenv import load_dotenv
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from evaluation_metrics import evaluate_sample
from models import build_model, resolve_device
from preprocessing import (DEFAULT_DATA_ROOT, Preprocessor, build_slice_index,
                           load_and_preprocess, split_by_volume, swap_normalization)
# the same seeding the evaluation uses, so training and evaluation cannot drift
from reproducibility import seed_everything


# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the U-Net for brain tumor segmentation")
    # Dashes are the project convention; --config_path stays as an alias because
    # the .vscode launch configs and the cluster job files already use it.
    parser.add_argument("--config-path", "--config_path", type=pathlib.Path,
                        dest="config_path", default=pathlib.Path("configs/train.yaml"),
                        help="the single hydra config describing the run")
    parser.add_argument("--model", default=None,
                        help="which architecture to train (see MODEL_REGISTRY in models.py)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--norm", choices=["zscore", "piecewise"], default=None,
                        help="swap the normalization step of the pipeline")
    parser.add_argument("--n-volumes", type=int, default=None,
                        help="use only this many volumes (for a quick run)")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default=None, help="auto | mps | cuda | cpu")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--out", default=None, help="directory holding the runs")
    parser.add_argument("--no-wandb", action="store_true",
                        help="train without logging to Weights & Biases (on by default)")
    parser.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE",
                        help="raw hydra overrides, e.g. train.loss.bce_weight=0.3")
    return parser.parse_args()


# argparse flag -> the config field it sets
# Reported every epoch on the validation split. The same list main.py reports on
# test, so the two tables line up column for column; "dice" is also the metric
# early stopping and the threshold sweep select on.
VAL_METRICS = ("dice", "iou", "sensitivity", "precision", "specificity")
SELECTION_METRIC = "dice"

FLAG_TO_KEY = {
    "model": "model.name",
    "epochs": "train.epochs",
    "batch_size": "data.batch_size",
    "lr": "train.lr",
    "n_volumes": "data.n_volumes",
    "num_workers": "data.num_workers",
    "device": "device",
    "seed": "seed",
    "run_name": "run_name",
    "out": "out_dir",
}


def load_config(args):
    """
    Read the config with hydra's compose API rather than @hydra.main, for two
    reasons: the convenient flags above stay real command line flags, and hydra
    does not change the working directory or create its own outputs/ tree (the
    project requires every path to be relative to the project root).

    The explicit --override arguments are applied last, so they always win.
    """
    # Before compose, not after: data.root is ${oc.env:BRATS_ROOT,...} and hydra
    # resolves it while composing, so the .env has to be in os.environ by then.
    load_dotenv()

    config_path = args.config_path.resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")

    overrides = [f"{key}={getattr(args, flag)}"
                 for flag, key in FLAG_TO_KEY.items() if getattr(args, flag) is not None]
    overrides += list(args.override)

    with initialize_config_dir(version_base=None, config_dir=str(config_path.parent)):
        cfg = compose(config_name=config_path.stem, overrides=overrides)

    # An empty BRATS_ROOT= line in .env is a *set* variable, so oc.env hands back
    # "" instead of falling back to the default. Treat it as unset.
    if not str(cfg.data.root).strip():
        cfg.data.root = str(DEFAULT_DATA_ROOT)

    if args.norm is not None:
        cfg.data.steps = swap_normalization(list(cfg.data.steps), args.norm)
    if args.no_wandb:
        cfg.wandb.enabled = False
    return cfg


# ----------------------------------------------------------------------------
# experiment tracking
# ----------------------------------------------------------------------------

def init_wandb(cfg):
    """
    Start a Weights & Biases run. On by default; --no-wandb turns it off.

    The credentials are read from .env (WANDB_API_KEY, WANDB_ENTITY,
    WANDB_PROJECT_NAME), which is in .gitignore - the key must never end up in
    the repository. .env.example documents the three fields.

    Every failure here is caught and downgraded to a warning: a training run of
    several hours must not die because a logging service is unreachable or a key
    is missing.
    """
    if not cfg.wandb.enabled:
        print("wandb: disabled\n")
        return None

    load_dotenv()
    project = cfg.wandb.project or os.getenv("WANDB_PROJECT_NAME")
    entity = cfg.wandb.entity or os.getenv("WANDB_ENTITY")

    if not os.getenv("WANDB_API_KEY") and cfg.wandb.mode == "online":
        print("wandb: WANDB_API_KEY is not set (see .env.example), "
              "continuing without logging\n")
        return None

    try:
        import wandb
        run = wandb.init(project=project, entity=entity, name=cfg.run_name,
                         mode=cfg.wandb.mode, tags=list(cfg.wandb.tags),
                         config=OmegaConf.to_container(cfg, resolve=True))
        print(f"wandb: logging to {run.url}\n")
        return run
    except Exception as error:                    # never let logging kill a run
        print(f"wandb: could not start ({error}), continuing without logging\n")
        return None


def wandb_log(run, payload, step=None):
    """Log if there is a run, ignore any failure - see init_wandb."""
    if run is None:
        return
    try:
        run.log(payload, step=step)
    except Exception as error:                    # pragma: no cover
        print(f"  wandb: log failed ({error})")


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------

class BratsSliceDataset(Dataset):
    """
    One item = one slice: the pre-processed modalities and the binary
    whole-tumor mask.

    The pre-processing is the same registry the baseline uses, so both models
    are fed by exactly the same code - only the list of steps differs. Nothing
    is cached: load_slice opens and closes the h5 file every time, which is what
    makes num_workers > 0 safe.

    Augmentation (train split only) is flips and multiples of 90 degrees. They
    are exact pixel permutations, so they cost nothing and cannot introduce
    interpolation artifacts into either the image or the mask. A brain is not
    left-right symmetric, but a tumor can sit on either side and at any
    orientation, so this is a legitimate way to quadruple the effective data.
    """

    def __init__(self, index, preprocessor, augment=None, seed=0):
        self.index = index.reset_index(drop=True)
        self.preprocessor = preprocessor
        self.augment = dict(augment) if augment else {}
        self.seed = seed

    def __len__(self):
        return len(self.index)

    def _augment(self, image, mask, rng):
        if self.augment.get("flip", False):
            if rng.random() < 0.5:
                image, mask = np.fliplr(image), np.fliplr(mask)
            if rng.random() < 0.5:
                image, mask = np.flipud(image), np.flipud(mask)
        if self.augment.get("rot90", False):
            k = rng.integers(4)
            if k:
                image, mask = np.rot90(image, k), np.rot90(mask, k)
        return image, mask

    def __getitem__(self, i):
        row = self.index.iloc[i]
        image, _, mask = load_and_preprocess(row, self.preprocessor)

        if self.augment:
            # seeded per (epoch-independent) item and worker, so a run stays
            # reproducible while every item still gets its own draw
            rng = np.random.default_rng((self.seed, i, torch.initial_seed() % (2 ** 32)))
            image, mask = self._augment(image, mask, rng)

        image = np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)
        mask = np.ascontiguousarray(mask, dtype=np.float32)[None]
        return torch.from_numpy(image), torch.from_numpy(mask)


def build_splits(cfg):
    """The same splits as the baseline: by volume, never by slice, same seed."""
    index = build_slice_index(cfg.data.root, tuple(cfg.data.slice_range))
    splits = split_by_volume(index, seed=cfg.seed, fractions=tuple(cfg.data.fractions),
                             n_volumes=cfg.data.n_volumes)

    volumes = {name: set(df["volume"]) for name, df in splits.items()}
    assert not (volumes["train"] & volumes["test"]), "volume leaked between train and test"
    assert not (volumes["val"] & volumes["test"]), "volume leaked between val and test"

    print(f"slices {cfg.data.slice_range[0]}-{cfg.data.slice_range[1]} of each volume")
    for name, df in splits.items():
        print(f"  {name:5s}: {len(volumes[name]):3d} volumes, {len(df):5d} slices "
              f"({df['has_tumor'].sum()} with tumor)")
    return splits


def check_in_channels(cfg, preprocessor, index):
    """
    The config says how many input channels the network has; the pipeline
    decides how many it actually produces (add_contrast_channels appends two).
    Check them against a real slice, so a pipeline change fails here with a
    clear message instead of somewhere inside the first convolution.
    """
    image, _, _ = load_and_preprocess(index.iloc[0], preprocessor)
    produced = image.shape[-1]
    if produced != cfg.model.in_channels:
        raise ValueError(
            f"the pipeline {list(cfg.data.steps)} produces {produced} channels but "
            f"model.in_channels is {cfg.model.in_channels}. Fix one of the two.")
    return produced


# ----------------------------------------------------------------------------
# loss
# ----------------------------------------------------------------------------

class BceDiceLoss(nn.Module):
    """
    BCE + soft Dice.

    On a tumor slice the tumor is about 2.6% of the pixels, so a network trained
    with BCE alone gets ~97% of the pixels right by predicting "background"
    everywhere and has little reason to move. The Dice term is scale free - it
    only compares the overlap to the size of the two regions - so an empty
    prediction scores 0 no matter how small the tumor is. BCE keeps the
    per-pixel probabilities calibrated, Dice makes the region right; the sum of
    the two is the standard choice for exactly this reason.

    The Dice part is computed per sample and then averaged, not over the whole
    batch at once, so a large tumor in one slice cannot hide a missed small one
    in another.
    """

    def __init__(self, bce_weight=0.5, dice_weight=0.5, smooth=1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits, target):
        probability = torch.sigmoid(logits).flatten(1)
        target_flat = target.flatten(1)

        intersection = (probability * target_flat).sum(dim=1)
        denominator = probability.sum(dim=1) + target_flat.sum(dim=1)
        soft_dice = (2 * intersection + self.smooth) / (denominator + self.smooth)

        return (self.bce_weight * self.bce(logits, target)
                + self.dice_weight * (1 - soft_dice.mean()))


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------

def train_one_epoch(net, loader, criterion, optimizer, device, desc):
    net.train()
    total, n = 0.0, 0
    for images, masks in tqdm(loader, desc=desc, leave=False):
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad(set_to_none=True)
        loss = criterion(net(images), masks)
        loss.backward()
        optimizer.step()

        total += loss.item() * len(images)
        n += len(images)
    return total / max(n, 1)


def _nanmean(values):
    """Mean over the slices where the metric is defined; nan if that is none of them."""
    values = np.asarray(values, dtype=float)
    return float(np.nanmean(values)) if np.any(~np.isnan(values)) else float("nan")


@torch.no_grad()
def validate(net, loader, criterion, device, thresholds=(0.5,), metrics=VAL_METRICS):
    """
    Validation loss plus the mean of every metric at each candidate threshold.

    The metrics come from the evaluate_metrics registry that produces the numbers
    in the report - a training-time approximation of the metric is how you end up
    reporting something you never actually optimized. Model selection still uses
    Dice alone; the rest are there to show *how* the network fails while it
    trains (over-segmenting vs missing the tumor).

    empty_score is left at nan, exactly as main.py does for its tumor-bearing
    table. That matters for precision: a network that predicts nothing at all -
    which is what the first epochs look like, the tumor being 2.6% of a slice -
    has tp+fp = 0, and scoring that as a free 1.0 would show a precision that
    starts perfect and gets worse. Undefined is the honest answer, and nanmean
    then averages only over the slices where the model committed to something.

    Returns (mean loss, {threshold: {metric: mean}}).
    """
    net.eval()
    total, n = 0.0, 0
    scores = {t: {name: [] for name in metrics} for t in thresholds}

    for images, masks in tqdm(loader, desc="  val", leave=False):
        images, masks = images.to(device), masks.to(device)
        logits = net(images)
        total += criterion(logits, masks).item() * len(images)
        n += len(images)

        probability = torch.sigmoid(logits).cpu().numpy()[:, 0]
        truth = masks.cpu().numpy()[:, 0] > 0.5
        for t in thresholds:
            for p, g in zip(probability, truth):
                for name, value in evaluate_sample(p >= t, g, metrics).items():
                    scores[t][name].append(value)

    return (total / max(n, 1),
            {t: {name: _nanmean(v) for name, v in d.items()} for t, d in scores.items()})


def save_curves(history, out_path):
    """
    Loss, the two reported metrics, and the two that explain them, for section 5.5.

    Sensitivity and precision get their own panel because their *crossing* is the
    story: the network starts out predicting almost nothing (high precision, no
    recall) and the Dice term in the loss is what pushes it off that.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="validation")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("BCE + soft Dice loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history["epoch"], history["val_dice"], color="tab:green", label="Dice")
    axes[1].plot(history["epoch"], history["val_iou"], color="tab:blue", label="IoU")
    axes[1].axhline(0.697, color="tab:green", ls="--", alpha=0.6, label="GMM Dice (test)")
    axes[1].axhline(0.596, color="tab:blue", ls="--", alpha=0.6, label="GMM IoU (test)")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("score")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Validation Dice / IoU")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    for name, color in [("sensitivity", "tab:orange"), ("precision", "tab:purple"),
                        ("specificity", "tab:gray")]:
        axes[2].plot(history["epoch"], history[f"val_{name}"], color=color, label=name)
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("score")
    axes[2].set_ylim(0, 1)
    axes[2].set_title("How it fails: recall vs precision")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    cfg = load_config(args)
    seed_everything(cfg.seed)
    start = time.time()

    device = resolve_device(cfg.device)
    out_dir = pathlib.Path(cfg.out_dir) / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(OmegaConf.to_yaml(cfg))
    print(f"device: {device}\noutput: {out_dir}\n")
    run = init_wandb(cfg)

    # -- data ----------------------------------------------------------------
    splits = build_splits(cfg)
    preprocessor = Preprocessor(list(cfg.data.steps))
    check_in_channels(cfg, preprocessor, splits["train"])

    # Validation is on tumor-bearing slices only: Dice is undefined on an empty
    # ground truth, and those slices would otherwise dominate the mean with a
    # free 1.0. The pipeline choice has to be driven by the hard cases.
    val_index = splits["val"][splits["val"]["has_tumor"]]
    if cfg.train.max_val_slices and len(val_index) > cfg.train.max_val_slices:
        val_index = val_index.sample(cfg.train.max_val_slices, random_state=cfg.seed)

    train_set = BratsSliceDataset(splits["train"], preprocessor,
                                  augment=cfg.data.augment, seed=cfg.seed)
    val_set = BratsSliceDataset(val_index, preprocessor, augment=None, seed=cfg.seed)

    loader_kwargs = dict(batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers,
                         persistent_workers=cfg.data.num_workers > 0)
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    print(f"\ntraining on {len(train_set)} slices, validating on {len(val_set)} "
          f"tumor-bearing slices")

    # -- model ---------------------------------------------------------------
    net = build_model(cfg.model).to(device)
    n_parameters = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"{cfg.model.name}: {n_parameters / 1e6:.2f}M trainable parameters\n")

    if run is not None:
        run.summary.update({"n_parameters": n_parameters,
                            "n_train_slices": len(train_set),
                            "n_val_slices": len(val_set),
                            "device": str(device)})

    criterion = BceDiceLoss(**dict(cfg.train.loss))
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.train.lr,
                                  weight_decay=cfg.train.weight_decay)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)
                 if cfg.train.scheduler == "cosine" else None)

    # -- loop ----------------------------------------------------------------
    history = []
    best_dice, best_epoch, epochs_without_improvement = -1.0, -1, 0
    checkpoint_config = OmegaConf.to_container(cfg, resolve=True)

    for epoch in range(1, cfg.train.epochs + 1):
        train_loss = train_one_epoch(net, train_loader, criterion, optimizer, device,
                                     desc=f"epoch {epoch}/{cfg.train.epochs}")
        val_loss, val_scores = validate(net, val_loader, criterion, device,
                                        thresholds=(cfg.eval.threshold,))
        val_scores = val_scores[cfg.eval.threshold]
        val_dice = val_scores[SELECTION_METRIC]
        if scheduler is not None:
            scheduler.step()

        record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                  **{f"val_{name}": value for name, value in val_scores.items()},
                  "lr": optimizer.param_groups[0]["lr"]}
        history.append(record)
        wandb_log(run, record, step=epoch)
        print(f"epoch {epoch:3d}/{cfg.train.epochs}  train {train_loss:.4f}  "
              f"val {val_loss:.4f}  "
              + "  ".join(f"{name[:4]} {value:.4f}" for name, value in val_scores.items()),
              end="")

        if val_dice > best_dice:
            best_dice, best_epoch, epochs_without_improvement = val_dice, epoch, 0
            torch.save({"state_dict": net.state_dict(), "config": checkpoint_config,
                        "threshold": float(cfg.eval.threshold), "epoch": epoch,
                        "val_dice": val_dice, "val_metrics": val_scores},
                       out_dir / "best.pt")
            print("   <- best")
        else:
            epochs_without_improvement += 1
            print()
            if (cfg.train.early_stop_patience
                    and epochs_without_improvement >= cfg.train.early_stop_patience):
                print(f"no improvement for {epochs_without_improvement} epochs, stopping")
                break

        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    # -- the decision threshold, chosen on validation only -------------------
    low, high, step = cfg.eval.threshold_sweep
    thresholds = tuple(np.round(np.arange(low, high + 1e-9, step), 3))
    net.load_state_dict(torch.load(out_dir / "best.pt", map_location="cpu")["state_dict"])
    net.to(device)
    # One pass, every threshold, every metric: the threshold is still chosen on
    # Dice alone, but this way the full metric set at the chosen threshold comes
    # out for free instead of costing another pass over the validation split.
    _, sweep = validate(net, val_loader, criterion, device, thresholds=thresholds)

    best_threshold = max(sweep, key=lambda t: sweep[t][SELECTION_METRIC])
    best_scores = sweep[best_threshold]
    print("\nthreshold sweep on the validation split:")
    print("  " + "  ".join(f"{t:.2f}:{s[SELECTION_METRIC]:.4f}" for t, s in sweep.items()))
    print(f"chosen threshold {best_threshold:.2f} (val Dice {best_scores['dice']:.4f}, "
          f"{best_scores['dice'] - best_dice:+.4f} vs 0.50)")
    print("validation at the chosen threshold: "
          + "  ".join(f"{name} {value:.4f}" for name, value in best_scores.items()))
    if best_threshold in (thresholds[0], thresholds[-1]):
        print(f"  WARNING: the best threshold is at the edge of the sweep "
              f"{thresholds[0]:.2f}-{thresholds[-1]:.2f}. The real optimum is probably "
              f"outside it - widen eval.threshold_sweep.")

    # -- outputs -------------------------------------------------------------
    torch.save({"state_dict": net.state_dict(), "config": checkpoint_config,
                "threshold": float(best_threshold), "epoch": best_epoch,
                "val_dice": best_scores[SELECTION_METRIC], "val_metrics": best_scores},
               out_dir / "best.pt")
    torch.save({"state_dict": net.state_dict(), "config": checkpoint_config,
                "threshold": float(best_threshold), "epoch": history[-1]["epoch"],
                "val_dice": history[-1]["val_dice"]}, out_dir / "last.pt")

    history = pd.DataFrame(history)
    history.to_csv(out_dir / "history.csv", index=False)
    sweep_table = pd.DataFrame([{"threshold": t, **s} for t, s in sweep.items()])
    sweep_table.to_csv(out_dir / "threshold_sweep.csv", index=False)
    # resolve=True so the config next to the checkpoint records the data root the
    # run actually used, not the literal ${oc.env:BRATS_ROOT,...} - otherwise the
    # provenance of a cluster run is unreadable once you are back on the laptop.
    OmegaConf.save(cfg, out_dir / "config.yaml", resolve=True)
    save_curves(history, out_dir / "curves.png")

    if run is not None:
        import wandb
        run.summary.update({"best_epoch": best_epoch,
                            "best_val_dice_at_0.5": best_dice,
                            "best_threshold": best_threshold,
                            **{f"best_val_{name}": value for name, value in best_scores.items()},
                            "gmm_baseline_test_dice": 0.697,
                            "gmm_baseline_test_iou": 0.596})
        wandb_log(run, {"curves": wandb.Image(str(out_dir / "curves.png")),
                        "threshold_sweep": wandb.Table(dataframe=sweep_table)})
        run.finish()

    print(f"\nbest epoch {best_epoch}, validation Dice {best_scores['dice']:.4f}, "
          f"IoU {best_scores['iou']:.4f}")
    print(f"wrote everything to {out_dir}/  ({time.time() - start:.0f} s)")
    print(f"\nnow evaluate on test:\n  python main.py --unet-checkpoint {out_dir}/best.pt")


if __name__ == "__main__":
    main()

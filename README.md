# Brain Tumor Segmentation from Multi-Modal MRI

**MRI Course 361.2.6501 — Final Project**

Or Berebi — 204327886
Yhonatan Gayer — 316389592

Binary whole-tumor segmentation on BraTS 2020. We compare a classical baseline — a
per-slice Gaussian mixture over the four modality intensities, restricted to a
FLAIR-based candidate region — against a 2D U-Net, using Dice and IoU.

On the 3194 tumor-bearing central slices of the held-out test split (92 of 93 test
volumes contain an annotated tumor in the slice band):

| model | Dice | IoU |
|---|---|---|
| GMM baseline (classical) | 0.699 ± 0.289 | 0.601 ± 0.289 |
| **U-Net (ours)** | **0.806 ± 0.248** | **0.728 ± 0.257** |

The U-Net wins on 80.8% of slices and on 88 of the 92 patients. The margin is widest
on small tumors — +0.17 Dice at 200–500 pixels against +0.06 above 5000 — which is
where the baseline's intensity ranking tends to pick the cortex instead of the tumor.

## Running it

```bash
conda env create -f environment.yml
conda activate mri_project
python main.py
```

That is the whole interface. `main.py` writes its output to `results/`, split in two:

| directory | what is in it |
|---|---|
| `results/figs/` | the 13 figures the report includes, and nothing else |
| `results/numbers/` | the five tables and summaries, plus the one figure produced along the way that did not go into the report |

`src/results_layout.py` is the only place that decides which of the two a file goes
to, so "what is in the report" is a directory listing rather than something you have
to check against the report by hand.

### With the dataset

The BraTS data is **not** in this repository. Point the code at it with either:

```bash
export BRATS_ROOT=/path/to/MRI_2026_datasets/Brats
python main.py

# or, equivalently
python main.py --data-root /path/to/MRI_2026_datasets/Brats
```

The folder must contain `BraTS2020_training_data/content/data/volume_<v>_slice_<s>.h5`.
If you unpack the dataset into `MRI_2026_datasets/Brats/` inside this repository, it is
found automatically.

## Layout

```
main.py             the only entry point
environment.yml     one-line environment
results/figs/       the figures the report includes
results/numbers/    the tables, and the figures that did not go into the report
src/                all the code, and the trained U-Net
```

| `src/` | what it does |
|---|---|
| `preprocessing.py` | reads the slices, splits the data **by volume**, runs the pre-processing pipeline |
| `models.py` | `GMMTumorSegmenter` (baseline) and `UNet` / `UNetTumorSegmenter` (ours) |
| `evaluation_metrics.py` | Dice, IoU, sensitivity, precision, specificity, and the result figures |
| `run_comparison.py` | runs every model over the test split and writes the tables and figures |
| `eda.py` | the exploratory data analysis |
| `analysis_comparison.py` | where the difference between the models comes from: Dice against tumor size, and per patient |
| `pipeline_diagrams.py` | the two pipeline diagrams |
| `results_layout.py` | the one definition of which outputs are report figures and which are not |
| `train.py` | trains the U-Net (not needed to reproduce the figures; the checkpoint is included) |
| `configs/train.yaml` | the single config describing a training run |
| `checkpoints/` | the trained U-Net behind every number above |

Run `python src/evaluation_metrics.py` to execute the metric self-tests, which check
Dice against `scipy.spatial.distance.dice` and assert `IoU = Dice / (2 - Dice)`.
`python src/analysis_comparison.py --self-test` checks that the tumor areas recovered
from the per-slice confusion matrices are exact.

## Method, in brief

* **Slice rule.** Central slices 60–100 of every volume, the same rule for both models
  and all splits. Inside that band 84.6% of slices contain tumor, against 42.7% over the
  whole volume.
* **Splits by volume, never by slice** — 60/15/25, seeded. Neighbouring slices of one
  patient are nearly identical images, so splitting slices at random would leak the test
  set into training. The test split is used exactly once.
* **Baseline.** Per-slice Gaussian mixture on the four intensities plus two contrast
  channels, inside a candidate region of FLAIR-bright pixels. Components are ranked by
  mean FLAIR/T2 brightness and the top ones called tumor — a physical criterion, since
  the whole tumor is hyperintense on both. Morphological clean-up, then a clamp to the
  brain mask.
* **Ours.** A 2D U-Net, depth 4, 32 base channels, ~7.8M parameters. Four channels in,
  a tumor mask out. BCE + soft Dice, 0.5/0.5, because the tumor is ~2% of a slice and
  plain BCE is minimised by predicting background everywhere. Trained on the whole brain
  with no candidate region. The decision threshold, 0.35, was swept on validation.

## Data

BraTS 2020 training set, 369 patients, four co-registered and skull-stripped sequences
per patient at 240×240×155, with expert annotations of the necrotic core, the
peritumoral edema and the enhancing tumor. We merge the three into a binary whole-tumor
mask.

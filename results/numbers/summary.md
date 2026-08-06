# Results

Slice rule: central slices 60-100, seed 0, split by volume.

## Tumor-bearing test slices (main result)

| model        | dice           | iou            | sensitivity    | precision      | specificity    |   n_samples |
|:-------------|:---------------|:---------------|:---------------|:---------------|:---------------|------------:|
| GMM baseline | 0.699 +- 0.289 | 0.601 +- 0.289 | 0.746 +- 0.263 | 0.760 +- 0.313 | 0.993 +- 0.012 |        3194 |
| U-Net        | 0.806 +- 0.248 | 0.728 +- 0.257 | 0.829 +- 0.236 | 0.844 +- 0.242 | 0.997 +- 0.005 |        3194 |

## All central test slices

| model        | dice           | iou            | sensitivity    | precision      | specificity    |   n_samples |
|:-------------|:---------------|:---------------|:---------------|:---------------|:---------------|------------:|
| GMM baseline | 0.616 +- 0.361 | 0.533 +- 0.343 | 0.787 +- 0.259 | 0.671 +- 0.390 | 0.991 +- 0.014 |        3813 |
| U-Net        | 0.710 +- 0.356 | 0.645 +- 0.344 | 0.856 +- 0.225 | 0.745 +- 0.361 | 0.997 +- 0.005 |        3813 |

## Reproducibility

- run: seed 0, central slices 60-100, split by volume 60/15/25
- evaluated on: 3813 slices, the whole test split
- GMM baseline: shipped calibration, device cpu (scikit-learn)
- U-Net: epoch 2, val Dice 0.8159, threshold 0.35, trained with seed 0 - device `auto` -> `mps`
- versions: python 3.10.20 on arm64 Darwin, numpy 1.26.4, scipy 1.15.2, scikit-learn 1.7.2, pandas 2.3.3, matplotlib 3.10.9, torch 2.13.0, PYTHONHASHSEED 0, OMP_NUM_THREADS 1, MKL_NUM_THREADS 1, KMP_DUPLICATE_LIB_OK TRUE

Two runs of this command on this machine are byte-identical, figures
included. The device matters: the same weights on cpu and on mps do not
agree to the last bit, so another backend will not reproduce the final
decimal. The baseline is scikit-learn and never touches the device.

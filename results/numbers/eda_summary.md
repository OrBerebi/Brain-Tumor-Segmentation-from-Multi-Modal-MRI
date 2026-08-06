# Exploratory data analysis

- volumes: **369**, slices: **57,195** (0-154 per volume)
- slices containing tumor: **24,422** (42.7%)
- after the central-slice rule (60-100): **15,129** slices, 12,803 with tumor (**84.6%**, up from 42.7% over the whole volume)
- whole tumor on a tumor slice: median **1264 px** = **2.2%** of the slice

## Tumor vs healthy tissue, per modality

Separation = (mean tumor - mean healthy) / pooled std, on z-scored intensities.

|       |   separation |
|:------|-------------:|
| FLAIR |     1.86709  |
| T1    |    -0.171782 |
| T1ce  |     0.148974 |
| T2    |     1.15072  |

The tumor stands out on FLAIR and T2, and barely on T1 - which is why the baseline ranks the GMM components by their FLAIR/T2 brightness.

## Intensity signature of the sub-regions (mean z-scored intensity)

|                         |   FLAIR |    T1 |   T1ce |   T2 |
|:------------------------|--------:|------:|-------:|-----:|
| NCR/NET (necrotic core) |    1.47 | -0.59 |  -0.45 | 1.39 |
| ED (edema)              |    1.72 |  0.08 |  -0.1  | 0.71 |
| ET (enhancing tumor)    |    1.65 | -0.08 |   2.04 | 0.79 |

T1ce is bright inside the enhancing tumor and dark inside the necrotic core, which is exactly what a contrast agent does. That is how we established that the channels are stored as [FLAIR, T1, T1ce, T2] and not in the order the dataset page suggests.

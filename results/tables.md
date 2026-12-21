# Echo Memory — Experimental Results

Generated on 2026-12-21 with Node v26.13.0. Runtime: 3594 ms.

All values are means over the listed seeds. Standard deviations are in `results/results.json`.
A cell marked `cos / top-1` shows mean cosine similarity to the true value vector, then top-1 nearest-value recall.

## 1. Clean capacity — mean cosine similarity

Config: keyDim=64, valueDim=64, reps=4, seeds=1, 2, 3, 4, 5.

| Method | N=8 | N=16 | N=32 | N=48 | N=64 | N=96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hebbian | 0.953 | 0.893 | 0.827 | 0.760 | 0.717 | 0.634 |
| Delta | 1.000 | 0.999 | 0.985 | 0.925 | 0.842 | 0.638 |
| SurpriseDelta | 0.971 | 0.923 | 0.871 | 0.856 | 0.814 | 0.637 |
| Echo | 1.000 | 0.999 | 0.985 | 0.908 | 0.809 | 0.591 |
| ModernHopfield | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Top-1 recall:

| Method | N=8 | N=16 | N=32 | N=48 | N=64 | N=96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hebbian | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Delta | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.88 |
| SurpriseDelta | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.89 |
| Echo | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 0.80 |
| ModernHopfield | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## 2. Noisy stream — cos / top-1 by corruption rate

Config: nFacts=16, keyDim=64, valueDim=64, reps=16, seeds=1, 2, 3, 4, 5, 6, 7, 8.
Corruption: with probability p, a value is replaced by a fresh random unit vector.

| Method | p=0.0 | p=0.2 | p=0.4 | p=0.5 | p=0.6 | p=0.7 | p=0.8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hebbian | 0.906 / 1.00 | 0.894 / 1.00 | 0.866 / 1.00 | 0.828 / 0.99 | 0.791 / 0.98 | 0.707 / 0.96 | 0.570 / 0.90 |
| Delta | 1.000 / 1.00 | 0.786 / 0.83 | 0.597 / 0.64 | 0.475 / 0.53 | 0.427 / 0.52 | 0.275 / 0.34 | 0.189 / 0.23 |
| SurpriseDelta | 0.933 / 1.00 | 0.749 / 0.82 | 0.557 / 0.62 | 0.440 / 0.52 | 0.412 / 0.52 | 0.266 / 0.36 | 0.184 / 0.22 |
| Echo | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 1.00 | 0.990 / 0.99 | 0.954 / 0.97 | 0.861 / 0.88 | 0.624 / 0.63 |
| ModernHopfield | 1.000 / 1.00 | 0.990 / 1.00 | 0.961 / 1.00 | 0.922 / 1.00 | 0.878 / 0.99 | 0.782 / 0.98 | 0.629 / 0.92 |

Memory footprint at the end of the p = 0.5 stream (mean over seeds):

| Method | Float64 values | Approx. KiB |
| --- | ---: | ---: |
| Hebbian | 4096 | 32.0 |
| Delta | 4096 | 32.0 |
| SurpriseDelta | 4096 | 32.0 |
| Echo | 6128 | 47.9 |
| ModernHopfield | 32768 | 256.0 |

## 3a. Write protection — cos / top-1 before and after one transient error per fact

Config: nFacts=16, reps=6, seeds=1, 2, 3, 4, 5, 6, 7, 8. Interference: one random wrong value per fact, in shuffled order.

| Method | Clean cos / top-1 | After error cos / top-1 |
| --- | ---: | ---: |
| Hebbian | 0.909 / 1.00 | 0.898 / 1.00 |
| Delta | 1.000 / 1.00 | 0.092 / 0.12 |
| SurpriseDelta | 0.936 / 1.00 | 0.031 / 0.05 |
| Echo | 1.000 / 1.00 | 1.000 / 1.00 |
| ModernHopfield | 1.000 / 1.00 | 0.987 / 1.00 |

## 3b. Legitimate drift — cos / top-1 against new values after r consistent updates

Config: nFacts=16, reps=6, rounds=6, seeds=1, 2, 3, 4, 5, 6, 7, 8.

| Method | r=1 | r=2 | r=3 | r=4 | r=6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hebbian | 0.142 / 0.33 | 0.278 / 0.65 | 0.396 / 0.87 | 0.495 / 0.96 | 0.635 / 1.00 |
| Delta | 0.878 / 1.00 | 0.977 / 1.00 | 0.995 / 1.00 | 0.999 / 1.00 | 1.000 / 1.00 |
| SurpriseDelta | 0.899 / 1.00 | 0.904 / 1.00 | 0.904 / 1.00 | 0.904 / 1.00 | 0.904 / 1.00 |
| Echo | -0.005 / 0.08 | -0.005 / 0.08 | 0.880 / 1.00 | 0.976 / 1.00 | 0.999 / 1.00 |
| ModernHopfield | 0.157 / 0.38 | 0.307 / 0.73 | 0.438 / 0.94 | 0.547 / 1.00 | 0.704 / 1.00 |

## 4. Query noise — cos / top-1 after clean learning

Config: nFacts=16, reps=6, seeds=1, 2, 3, 4, 5, 6, 7, 8.

| Method | noise=0.00 | noise=0.25 | noise=0.50 | noise=0.75 | noise=1.00 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hebbian | 0.901 / 1.00 | 0.670 / 0.93 | 0.434 / 0.54 | 0.353 / 0.41 | 0.245 / 0.21 |
| Delta | 1.000 / 1.00 | 0.649 / 0.86 | 0.395 / 0.43 | 0.314 / 0.30 | 0.197 / 0.16 |
| SurpriseDelta | 0.930 / 1.00 | 0.657 / 0.91 | 0.410 / 0.48 | 0.334 / 0.37 | 0.221 / 0.20 |
| Echo | 1.000 / 1.00 | 0.649 / 0.86 | 0.395 / 0.43 | 0.314 / 0.30 | 0.197 / 0.16 |
| ModernHopfield | 1.000 / 1.00 | 0.954 / 0.95 | 0.601 / 0.51 | 0.503 / 0.41 | 0.323 / 0.20 |

## 5. Ablation at p = 0.5

Config: noise=0.5, nFacts=16, reps=16, seeds=1, 2, 3, 4, 5, 6, 7, 8.

| Variant | Cosine | Top-1 |
| --- | ---: | ---: |
| Echo (full, K = 3) | 0.997 | 1.00 |
| Echo, K = 1 | 0.530 | 0.57 |
| Echo, K = 2 | 0.999 | 1.00 |
| Echo, K = 5 | 0.982 | 0.99 |
| Echo, K = never | 0.476 | 0.51 |
| Echo, no consistent refinement | 0.911 | 1.00 |
| Echo, one candidate slot | 0.867 | 0.88 |


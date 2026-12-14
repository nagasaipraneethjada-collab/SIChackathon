# Temporal results (Person 2)

## Ablation (DHF1K videos 1-50, clip step 4, 8 epochs, mean of epochs 5-8)

| Variant | Val flicker (lower is better) | Val CC |
|---|---|---|
| full | 0.00068 | 0.356 |
| no_reset | 0.00073 | 0.354 |
| no_flow | 0.00077 | 0.379 |
| no_memory (frame by frame) | 0.00148 | 0.367 |
| no_temporal_loss | 0.00157 | 0.370 |

Notes: single seed, 10 validation videos, GPU runs are not exactly repeatable (CC varies about 0.02 between identical runs). Flicker is measured against our own frame-by-frame variant, not against TASED-Net. Memory and temporal loss only help together (about 54% less flicker). No measurable benefit from flow at 7x7 feature resolution (hypothesis: too coarse; map-level warp is the next test).

## Cut recovery (stitched DHF1K validation videos 41-50, cut at frame 60, tol 0.002, 3 matching frames in a row)

| Variant | Recovery (frames) |
|---|---|
| With reset | 0 in 8/8 pairs (target <= 2) |
| Without reset | 10, 12, 34; never recovered within 60 frames in 5/8 pairs |

Notes: tol 0.02 was too loose to separate the variants, so 0.002 was used. Detector found all 8 cuts at frame 60 (hard cuts only); extra detections at 63, 82, 3 inside single videos are unchecked. 8 pairs, one model.

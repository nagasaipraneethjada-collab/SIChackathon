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

## Map-level warp (decoder at 56x56 sees the flow-warped previous map), seed 0, mean of epochs 5-8

| Variant | Val flicker | Train flicker | Val CC |
|---|---|---|---|
| map warp, flow on | 0.00043 | 0.00047 | 0.326 |
| map warp, flow off (control) | 0.00054 | 0.00052 | 0.361 |
| (full, 7x7 memory warp, for reference) | 0.00068 | 0.00066 | 0.356 |

Notes: a 56x56 recurrent map cuts flicker about 21% even without flow; flow adds about 10-20% more but CC is about 0.035 lower (possibly copying the previous map). Single seed, so not conclusive; seeds 1 and 2 pending.

## Map warp, 3 seeds (0,1,2), mean of epochs 5-8

| Variant | Val flicker | Val CC |
|---|---|---|
| map warp, flow on | 0.00055 | 0.342 |
| map warp, flow off | 0.00073 | 0.364 |

Flow lowers val flicker in 3/3 seeds (about 24% on average; train flicker about 11%) and lowers CC in 3/3 seeds (about 0.02). The earlier "recurrent map alone helps" claim from seed 0 did not hold across seeds. full (7x7 warp) was run with one seed only: 0.00068 / 0.356.

## full (7x7) vs map warp + flow, 3 seeds, mean of epochs 5-8

| Design | Val flicker | Train flicker | Val CC |
|---|---|---|---|
| full (7x7) | 0.00064 | 0.00062 | 0.360 |
| map warp + flow | 0.00055 | 0.00051 | 0.342 |

Map warp has lower train flicker in 3/3 seeds, but on validation only seed 0 shows a clear gain (seeds 1 and 2 about 2-3% lower), and CC is lower in 3/3 seeds. Net: small, uncertain gain at a small accuracy cost. Both designs reduce flicker about 54% versus frame-by-frame.

## Stage 2 on Person 1 spatial model (DHF1K videos 1-50, scale-free temporal loss, lam 5, mean of epochs 5-8)

| Variant | Scale-free flicker | CC | Spatial loss |
|---|---|---|---|
| spatial model only | 0.1114 | 0.357 | 2.557 |
| full | 0.0540 | 0.362 | 2.630 |
| no_flow | 0.0666 | 0.363 | 2.653 |
| no_memory | 0.1357 | 0.385 | 2.426 |
| no_temporal_loss | 0.1524 | 0.353 | 2.612 |

Notes: the first stage-2 run used an absolute-difference temporal loss and the model "won" by dimming its maps (8x lower mean brightness); that result was retracted. The temporal error is now computed on maps divided by their own mean. Flow was lower in 8/8 epochs vs no_flow. Single seed, 10 validation videos. Cut recovery not yet tested on this model.

## Brightness check and cut recovery, stage 2 (DHF1K videos 41-50 for recovery)

Brightness/contrast of the new full model (lam 5) matches Person 1's spatial model (mean 0.048 vs 0.066, std 0.112 vs 0.111), scale-free flicker 0.050 vs 0.111 (-55%), CC 0.384: the gain is not from flat maps. Flow: 0.050 vs 0.064 without flow (-22%).

Cut recovery (192x256, per-frame normalised maps, cut at frame 60, 3 matching frames in a row):

| | tol 0.05 | tol 0.02 |
|---|---|---|
| with reset | 0 frames, 8/8 | 0 in 7/8, 20 in one pair (44+45), mean 2.5 |
| without reset | never recovered 8/8 | never recovered 8/8 |

The 20-frame pair is unexplained. Result is largely by construction (reset zeroes memory) and depends on the cut detector finding the cut.

## Stage 2, 3 seeds (0,1,2), lam 5, mean of epochs 5-8

| Variant | Val scale-free flicker | Val CC |
|---|---|---|
| spatial model only | 0.1114 | 0.357 |
| full (flow on) | 0.0537 | 0.367 |
| no_flow | 0.0664 | 0.377 |

Flow lowers flicker in 3/3 seeds (17-22%, mean 19%) with no reliable CC change. Full model: 52% less flicker than the spatial model alone. Best validation CC occurs at epoch 1-3 in every run and decays afterwards (overfitting on 50 videos): use early stopping or more data.

## Spatial model on DHF1K (39 frames, videos 41-50)
Preprocessing parity (her PIL resize vs our cv2 INTER_AREA): predictions CC 0.998 with each other, CC vs ground truth 0.345 vs 0.348, so no effect. Blurring predictions: 0.348 -> 0.350, no gain. Average-of-training-maps baseline 0.310 vs her model 0.348. Conclusion: low DHF1K CC is domain shift (SALICON images -> video), not a preprocessing bug. Next: fine-tune on DHF1K.

## Final: trained on DHF1K videos 1-600, evaluated on official validation videos 601-700 (1873 clips)

| | CC | SIM | KL | Scale-free flicker |
|---|---|---|---|---|
| spatial model only (Person 1) | 0.372 | 0.268 | 1.888 | 0.1192 |
| with temporal module | 0.418 | 0.311 | 1.722 | 0.0404 |

Flicker -66%, CC +0.046. Cut recovery on 8 stitched pairs from videos 601-616: 0 frames with reset (8/8, tol 0.05 and 0.02), never recovered without reset (8/8). Hard cuts only. Not yet compared against TASED-Net.

## Reframe demo (20 official val videos, 601-620)
Jitter px/frame: spatial 8.51, spatial+smoothing 2.18, temporal 2.11, temporal+smoothing 0.78. Tracking error px: 55.6 / 52.4 / 52.8 / 52.1 (no real difference). Only video 614 has cuts. Claim: stable crop without post-processing; tracking accuracy unchanged.

## Final, 3 seeds (600 videos, official val 601-700, 1873 clips)
Spatial only: CC 0.372, SIM 0.268, KL 1.888, flicker 0.1192.
Temporal module, seeds 0/1/2: CC 0.418/0.424/0.416, SIM 0.311/0.319/0.313, KL 1.722/1.696/1.746, flicker 0.0404/0.0399/0.0381.
Mean: CC 0.419, SIM 0.314, KL 1.721, flicker 0.0395 (-66.9% vs spatial only; range -66.1% to -68.0%). CC gain +0.044 to +0.053 in every seed.

## v2 (32-frame training), continuous full-video evaluation, seed 0, videos 601-700, 60273 frames
Spatial only / v1 / v2: CC 0.3707 / 0.3544 / 0.4123; SIM 0.2679 / 0.2308 / 0.2812; KL 1.887 / 1.973 / 1.745; normalized MC error 0.1148 / 0.0412 / 0.0395; raw MC error 0.0073 / 0.0013 / 0.0023. v2 fixes the long-sequence drift of v1. Seeds 1 and 2 pending. Design choice made on the validation videos.

## v2 (32-frame training), continuous full-video evaluation, seed 0, videos 601-700, 60273 frames
Spatial only / v1 / v2: CC 0.3707 / 0.3544 / 0.4123; SIM 0.2679 / 0.2308 / 0.2812; KL 1.887 / 1.973 / 1.745; normalized MC error 0.1148 / 0.0412 / 0.0395; raw MC error 0.0073 / 0.0013 / 0.0023. v2 fixes the long-sequence drift of v1. Seeds 1 and 2 pending. Design choice made on the validation videos.

## v2, 3 seeds, continuous full-video evaluation (common evaluation framework, videos 601-700, 60273 frames)
Spatial only / v2 mean (std): CC 0.3707 / 0.4077 (0.0041) = +10.0%; KL 1.887 / 1.768 (0.022) = -6.3%; normalized MC error 0.1148 / 0.0389 (0.0016) = -66.1%; raw MC error 0.0073 / 0.0027 (0.0004) = -62.8%; SIM 0.2679 / 0.2734 (0.0078) = +2.1% (seed 1 below baseline, not a consistent gain); MSE 0.0156 / 0.0153 (0.0048), not consistent (seed 2 worse). CC, KL and temporal error improve in all 3 seeds.

## Cut recovery, v2 model (seed 0), 8 stitched pairs (601+602 ... 615+616), cut at frame 60
With reset: 0 frames, never recovered 0/8, at tolerances 0.05 and 0.02. Without reset: never recovered 8/8. Hard cuts only.

## Cut recovery, v2 model (seed 0), 8 stitched pairs (601+602 ... 615+616), cut at frame 60
With reset: 0 frames, never recovered 0/8, at tolerances 0.05 and 0.02. Without reset: never recovered 8/8. Hard cuts only.

## Boundary proxy, guided filter (v2 seed 0, videos 601-700, 1873 clips, clip-based)
Boundary F-score = contour of the map at 25% of its max vs the same for the ground-truth fixation map, 2 px tolerance (proxy: ground truth is a blurred fixation map, not object boundaries). Spatial 0.087 / spatial+guided filter 0.079 / temporal 0.104 / temporal+guided filter 0.098. CC unchanged by the filter (0.372/0.374, 0.428/0.428); flicker 0.1192/0.1117 and 0.0540/0.0505. The temporal module raises the proxy by 19% relative; the guided filter (radius 6, eps 0.01) does not help it.

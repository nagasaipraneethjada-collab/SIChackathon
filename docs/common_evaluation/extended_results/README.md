# Extended DHF1K Video Saliency Evaluation

## 1. Executive Summary

This experiment extends the common video saliency evaluation
framework with fixation-based accuracy metrics and
motion-compensated temporal correlation.

The SALICON-pretrained spatial baseline is compared against
Temporal V2 (seed 0) using continuous inference on 50 videos
from the official DHF1K validation split.

Key findings:

- CC improves by 13.68%.
- NSS improves by 10.40%.
- Fixation ROC-AUC improves by 2.65%.
- Raw motion-compensated error decreases by 67.09%.
- Normalized motion-compensated error decreases by 65.28%.
- TCC increases by 0.015568 in absolute terms.
- All three temporal performance metrics improve across
  all 50 evaluated videos.
- Shuffled AUC decreases by 8.02%.

These findings complement the earlier 100-video,
three-seed common evaluation.

## 2. Experimental Scope

| Property | Value |
|---|---|
| Dataset | DHF1K |
| Split | Official validation subset |
| Video IDs | 601-650 |
| Videos | 50 |
| Frames per model | 32,928 |
| Transitions per model | 32,878 |
| Temporal checkpoint | V2 seed 0 |
| Inference mode | Continuous |
| Batch size | 1 |
| Input resolution | 192 x 256 |
| Temporal metric resolution | 48 x 64 |
| Precision | FP32 |
| Device | Apple M3 MPS |
| Evaluation date | 2027-01-01 |
| Protocol | 1.2-draft |
| Output schema | 1.1 |

The evaluated videos are the first 50 videos of the
official validation split, not a randomly sampled subset
or an independent held-out test set.

## 3. Model Architectures

### Spatial Baseline

- MobileNetV3-Small encoder.
- Lightweight depthwise-separable convolutional decoder.
- SALICON spatial pretraining.
- 1,014,449 architecture parameters.
- Independent prediction for each frame.

### Temporal V2

- Frozen spatial encoder and decoder.
- Farneback optical flow.
- Motion-aligned ConvGRU.
- 64 recurrent hidden channels.
- 1,310,193 total architecture parameters.
- Training clip length of 32 frames.
- Training seed 0.
- Continuous recurrent inference during evaluation.

The temporal checkpoint contains the same spatial weights
as the evaluated spatial baseline.

## 4. Evaluation Protocol

Both models receive identical frames and use shared
preprocessing and metric implementations.

Frames are processed sequentially in their original order.
The temporal model retains its recurrent state across frames.

State resets occur at video boundaries and detected scene
cuts. No periodic resets are used.

The shared motion processor computes current-to-previous
optical flow. Temporal evaluation uses motion-aligned
predictions and valid pixel masks incorporating image
bounds and photometric consistency.

Eleven scene cuts are detected across three videos.
Transitions crossing these cuts are excluded from
temporal metric calculations.

## 5. Evaluation Metrics

### Spatial and Fixation Accuracy

- CC: Pearson correlation.
- SIM: histogram intersection of normalized saliency maps.
- KL: divergence from the target saliency distribution.
- MSE: mean squared prediction error.
- NSS: normalized saliency at fixation locations.
- Fixation AUC: ROC-AUC using binary fixation labels.
- sAUC: custom cross-video shuffled fixation ROC-AUC.

Fixation AUC is reported using its implementation-specific
name rather than claiming exact equivalence to every
official AUC-Judd implementation.

The shuffled AUC protocol samples fixation negatives
from other evaluated videos, excluding the current video
and positive fixation pixels. Ten repetitions are used
with a deterministic seed of 42.

### Temporal Metrics

- Raw MC error: mean absolute motion-compensated
  prediction difference over valid pixels.
- Normalized MC error: motion-compensated prediction
  difference after mean normalization.
- TCC: masked Pearson correlation between consecutive
  motion-aligned predictions.
- GT-TCC: corresponding correlation between consecutive
  motion-aligned ground-truth maps.

GT-TCC is a contextual reference, not a performance
target or an upper bound on prediction TCC.

## 6. Primary Results

Spatial and fixation metrics are frame-weighted.
Temporal metrics are transition-weighted.

Positive relative improvement indicates better performance,
including reductions for error metrics.

| Metric | Spatial | Temporal V2 | Improvement |
|---|---:|---:|---:|
| CC | 0.366250 | 0.416367 | +13.68% |
| SIM | 0.264277 | 0.281076 | +6.36% |
| KL | 1.917109 | 1.737183 | +9.39% |
| MSE | 0.015854 | 0.012812 | +19.19% |
| NSS | 2.008722 | 2.217574 | +10.40% |
| Fixation AUC | 0.867567 | 0.890554 | +2.65% |
| sAUC | 0.704762 | 0.648263 | -8.02% |
| Raw MC error | 0.007348 | 0.002418 | +67.09% |
| Normalized MC error | 0.117578 | 0.040821 | +65.28% |
| TCC | 0.981899 | 0.997467 | +0.015568 absolute |
| GT-TCC | 0.835439 | 0.835439 | Reference only |

![Relative improvement](figures/02_extended_relative_improvement.png)

Full-precision results are available in
[tables/primary_results.csv](tables/primary_results.csv).

Equal-weight per-video results are available in
[tables/video_weighted_results.csv](tables/video_weighted_results.csv).

## 7. Per-Video Performance Consistency

| Metric | Improved | Degraded |
|---|---:|---:|
| CC | 39 | 11 |
| SIM | 34 | 16 |
| KL | 38 | 12 |
| MSE | 39 | 11 |
| NSS | 36 | 14 |
| Fixation AUC | 38 | 12 |
| sAUC | 10 | 40 |
| Raw MC error | 50 | 0 |
| Normalized MC error | 50 | 0 |
| TCC | 50 | 0 |

![Per-video consistency](figures/03_extended_video_consistency.png)

Temporal improvements are consistent across all evaluated
videos. Spatial and fixation improvements are less universal.

The sAUC degradation occurs in 40 of the 50 videos and
must be considered when interpreting model quality.

## 8. Metric Coverage

| Metric group | Total per model | Valid per model |
|---|---:|---:|
| Spatial and fixation metrics | 32,928 | 32,928 |
| Raw MC error | 32,878 | 32,867 |
| Normalized MC error | 32,878 | 32,867 |
| TCC | 32,878 | 32,867 |
| GT-TCC | 32,878 | 32,866 |

All frame metrics have complete coverage.

Eleven transitions are excluded because of detected scene
cuts. GT-TCC has one additional constant-map exclusion
in video 635, between frames 505 and 506.

Both models have identical valid support for each metric.

## 9. Temporal Correlation Analysis

![Temporal correlation](figures/05_extended_temporal_correlation.png)

The increase in TCC is accompanied by reductions in
both raw and normalized motion-compensated error.

Normalized error is particularly relevant because raw
prediction differences can be influenced by magnitude.

Prediction TCC exceeds GT-TCC for both models. This does
not imply that prediction quality exceeds human ground
truth. Smooth predictions can exhibit stronger temporal
correlation than changing ground-truth maps.

High TCC alone does not establish spatial accuracy.

## 10. Independent Results Validation

| Audit component | Checks passed |
|---|---:|
| Manifest and checkpoint integrity | 76 |
| Raw record validity | 385 |
| Independent aggregation | 10,704 |
| Independent paired comparisons | 426 |
| Temporal exclusion verification | 255 |
| Publication table verification | 1,415 |
| Total | 13,261 |

Failed checks: 0.

Aggregate statistics and paired comparisons were
independently recomputed from recorded metric values.

Pixel-level metric calculations, optical flow and
underlying pixel masks were not independently recomputed.

The recorded audit summary is available in
[provenance/audit_summary.json](provenance/audit_summary.json).

## 11. Runtime and Resource Usage

The evaluation was executed on an Apple M3 MacBook Air
with 8 GB unified memory using PyTorch MPS.

- Internal evaluation runtime: approximately 7,795 seconds.
- End-to-end wall time: approximately 7,804 seconds.
- Peak resident memory: approximately 704 MiB.
- Observed swap activity: zero.
- Original evaluation exit status: successful.
- Overall evaluation throughput: approximately 4.22 FPS.

This runtime includes two-model evaluation, fixation
processing, optical flow, metric calculations and
aggregation.

It is not a deployment inference benchmark and must not
be compared directly with the real-time on-device target.

## 12. Reproduction

### Published Figure Reproduction

From the repository root, with dependencies installed:

    python scripts/plot_extended_results.py --published

Regenerated figures are written to:

    results/common_evaluation/extended_final_analysis/reproduced_published_figures/

Model checkpoints and DHF1K data are not required for
figure reproduction.

### Model Evaluation Reproduction

The original evaluation used the following command:

    python -m evaluation.video.cli \
      --config configs/video_evaluation_official_v2_extended_seed0.yaml \
      --device mps \
      --max-videos 50 \
      --run-id extended_mps_50videos_seed0 \
      --progress-every 500

Use a new run ID when repeating an existing evaluation
to avoid an output-directory collision.

Model evaluation requires the DHF1K video, saliency-map
and fixation-map data, matching model checkpoints and
compatible software dependencies.

Evaluation implementation commit:

    2a4c761b9b6d072e1201e392643ec4d7f53b3bb3

Exact settings and checkpoint identities are recorded in:

- [Configuration snapshot](provenance/config_snapshot.yaml)
- [Run metadata](provenance/run_metadata.json)

## 13. Published Artifacts

### Tables

- [Primary results](tables/primary_results.csv)
- [Video-weighted results](tables/video_weighted_results.csv)
- [Per-video results](tables/per_video_results.csv)
- [Video improvement counts](tables/video_improvement_counts.csv)
- [Metric coverage](tables/metric_coverage.csv)

### Figures

Each figure is available as a 300 DPI PNG and vector PDF.

1. [Metric comparison](figures/01_extended_metric_comparison.pdf)
2. [Relative improvement](figures/02_extended_relative_improvement.pdf)
3. [Video consistency](figures/03_extended_video_consistency.pdf)
4. [Per-video distributions](figures/04_extended_per_video_distributions.pdf)
5. [Temporal correlation](figures/05_extended_temporal_correlation.pdf)

### Provenance

- [Audit summary](provenance/audit_summary.json)
- [Configuration snapshot](provenance/config_snapshot.yaml)
- [Run metadata](provenance/run_metadata.json)
- [Temporal exclusions](provenance/temporal_exclusions.csv)
- [Frame comparison coverage](provenance/frame_comparison_coverage.csv)
- [Temporal comparison coverage](provenance/temporal_comparison_coverage.csv)

The original per-frame and per-transition CSV files
are retained locally and are not included in this
compact publication package.

## 14. Limitations

- Only one temporal training seed is evaluated.
- Only 50 of the 100 official validation videos are used.
- The subset is deterministic rather than randomly sampled.
- Temporal V2 development was informed by earlier
  official-validation experiments.
- These are not independent held-out test results.
- Statistical significance and seed-level uncertainty
  are not established by this experiment.
- Custom sAUC may not be directly comparable with
  external benchmark implementations.
- Center bias or excessive smoothing may contribute
  to sAUC degradation, but the cause is unverified.
- High TCC alone does not establish spatial accuracy.
- Scene-cut recovery latency is not measured here.
- Boundary F-score, external baseline comparisons
  and Android deployment performance are not measured.
- Independent validation covers recorded metrics and
  aggregation, not pixel-level recomputation.

## 15. Conclusion

Temporal V2 demonstrates substantially improved temporal
stability while improving six of seven evaluated spatial
and fixation accuracy metrics on the 50-video subset.

All evaluated videos improve in raw motion-compensated
error, normalized motion-compensated error and TCC.

The 65.28% reduction in normalized motion-compensated
error provides evidence of improved temporal consistency.

The shuffled AUC degradation remains an important limitation.

These results complement the earlier 100-video,
three-seed evaluation of the motion-aware architecture.

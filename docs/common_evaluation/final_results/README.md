# Final Common Evaluation Results

## 1. Executive Summary

This report presents the common evaluation of the SALICON-pretrained
spatial saliency model and two versions of the motion-aware temporal
saliency model on the official DHF1K validation split.

Temporal V1 was trained using 8-frame clips, while Temporal V2
used 32-frame clips. Both versions were evaluated using three
independently trained temporal checkpoints.

The transition from V1 to V2 was motivated by continuous-inference
performance observed on the official DHF1K validation split
(videos 601-700). The selection of V2 was therefore informed
by validation results rather than an independent held-out test set.

Temporal V2 provides a better overall balance between spatial
saliency accuracy and temporal consistency than Temporal V1.

The primary findings are:

Relative to the spatial baseline, Temporal V2 achieves:

- CC improvement of 9.99%.
- KL divergence reduction of 6.29%.
- Normalized motion-compensated temporal error reduction of 66.14%.
- Raw motion-compensated temporal error reduction of 62.77%.

All four metrics improve in each of the three evaluated V2 seeds.

SIM and MSE do not show consistent improvement across seeds.
They are retained in the complete numerical tables and figures
for transparency, but are not included among the headline
improvement claims.

These findings describe validation-set performance rather than
independent held-out test performance.

## 2. Evaluation Protocol

| Property | Configuration |
|---|---|
| Dataset | DHF1K |
| Split | Official validation |
| Video IDs | 601-700 |
| Videos | 100 |
| Frames per model per run | 60,273 |
| Within-video transitions | 60,173 |
| Valid temporal transitions | 60,129 |
| Excluded scene-cut transitions | 44 |
| Input resolution | 192 x 256 |
| Temporal metric resolution | 48 x 64 |
| Frame stride | 1 |
| Inference | Continuous full-video |
| Precision | FP32 |
| Temporal training seeds | 0, 1, 2 |
| Total evaluation runs | 6 |
| Periodic recurrent resets | Disabled |

Recurrent state is reset at video boundaries and detected scene cuts.
No artificial transitions are created between videos.

The same spatial baseline, frame identities, transition identities,
preprocessing and metric coverage are preserved across all six runs.

## 3. Evaluated Models

### Spatial baseline

MobileNetV3-Small encoder with a lightweight saliency decoder,
pretrained on SALICON.

- Parameters: 1,014,449.
- Independent frame-by-frame inference.
- Identical checkpoint across all six runs.

### Temporal V1

Frozen spatial model with a motion-aware ConvGRU temporal module.

- Training clip length: 8 frames.
- Total parameters: 1,310,193.
- Temporal parameters: 295,744.

### Temporal V2

The same model architecture with longer training clips.

- Training clip length: 32 frames.
- Total parameters: 1,310,193.
- Temporal parameters: 295,744.

Training settings other than clip length also differed between
versions. Therefore, the comparison does not isolate clip length
as the sole causal factor.

## 4. Evaluation Metrics

- CC: Pearson correlation coefficient; higher is better.
- SIM: normalized histogram intersection; higher is better.
- KL: Kullback-Leibler divergence; lower is better.
- MSE: mean squared error; lower is better.
- Raw MC error: motion-compensated prediction difference;
  lower is better.
- Normalized MC error: motion-compensated difference after
  per-frame mean normalization; lower is better.

Temporal metrics use current-to-previous optical flow, valid
in-bounds pixels and photometric consistency masking.

Detected scene-cut transitions are excluded from temporal metrics.

Normalized MC error reduces sensitivity to prediction magnitude
and is the primary temporal consistency measure.

### Metrics not calculated

NSS, AUC-Judd (AUC-J), shuffled AUC (sAUC) and temporal
correlation coefficient (TCC) were not calculated in the
six final continuous DHF1K evaluation runs.

Fixation-based evaluation was disabled for these experiments,
and TCC was not included in the evaluated metric set.
No performance claims are made for these unevaluated metrics.

## 5. Primary Three-Seed Results

Spatial metrics are frame-weighted and temporal metrics are
transition-weighted. Temporal results are reported as the mean
and sample standard deviation across three training seeds.

Positive improvement percentages always indicate better performance.

| Metric | Spatial | V1 mean +/- SD | V2 mean +/- SD | V1 improvement | V2 improvement |
|---|---:|---:|---:|---:|---:|
| CC | 0.370682 | 0.354176 +/- 0.000253 | 0.407718 +/- 0.004090 | -4.45% | +9.99% |
| SIM | 0.267882 | 0.234551 +/- 0.005224 | 0.273447 +/- 0.007782 | -12.44% | +2.08% |
| KL | 1.886886 | 1.972359 +/- 0.005248 | 1.768222 +/- 0.022004 | -4.53% | +6.29% |
| MSE | 0.015635 | 0.008502 +/- 0.001574 | 0.015337 +/- 0.004809 | +45.63% | +1.91% |
| Raw MC error | 0.007331 | 0.001213 +/- 0.000192 | 0.002729 +/- 0.000448 | +83.46% | +62.77% |
| Normalized MC error | 0.114783 | 0.041318 +/- 0.001891 | 0.038869 +/- 0.001601 | +64.00% | +66.14% |

## 6. Interpretation

Temporal V1 substantially reduces temporal variation but degrades
CC, SIM and KL during continuous full-video evaluation.

Temporal V2 mitigates this accuracy degradation while preserving
strong temporal consistency.

Compared with V1, V2 improves CC, SIM, KL and normalized MC error,
but produces higher MSE and raw MC error.

The exceptionally low raw temporal error of V1 should not be
interpreted independently of prediction magnitude and spatial
accuracy. Smoother or lower-amplitude predictions can reduce
raw temporal error without improving saliency quality.

V2 is preferred for subsequent integration because it provides
a stronger observed accuracy-consistency balance.

## 7. Video-Weighted Sensitivity Analysis

Equal-video weighting prevents longer videos from dominating
the aggregate results.

| Metric | Spatial | V1 mean | V2 mean | V1 improvement | V2 improvement |
|---|---:|---:|---:|---:|---:|
| CC | 0.368609 | 0.350005 | 0.403639 | -5.05% | +9.50% |
| SIM | 0.267650 | 0.235758 | 0.274044 | -11.92% | +2.39% |
| KL | 1.896435 | 1.978571 | 1.777877 | -4.33% | +6.25% |
| MSE | 0.015603 | 0.008587 | 0.015325 | +44.96% | +1.78% |
| Raw MC error | 0.007275 | 0.001215 | 0.002704 | +83.31% | +62.83% |
| Normalized MC error | 0.114989 | 0.041160 | 0.039119 | +64.20% | +65.98% |

The principal conclusions remain consistent under both
observation-weighted and video-weighted aggregation.

## 8. Cross-Seed Video Consistency

Number of validation videos showing improvement over the
spatial baseline in all three temporal training seeds.

| Metric | V1 | V2 |
|---|---:|---:|
| CC | 30/100 | 58/100 |
| SIM | 19/100 | 55/100 |
| KL | 27/100 | 62/100 |
| MSE | 80/100 | 17/100 |
| Raw MC error | 100/100 | 100/100 |
| Normalized MC error | 100/100 | 100/100 |

Both temporal versions improve both temporal error metrics
at the per-video aggregate level for all 100 validation videos
in all three seeds.

This does not imply improvement on every individual transition.

## 9. Research Figures

### Figure 1. Model metric comparison

![Model metric comparison](figures/01_model_metric_comparison.png)

[Vector PDF](figures/01_model_metric_comparison.pdf)

### Figure 2. Relative improvement

![Relative improvement](figures/02_relative_improvement.png)

[Vector PDF](figures/02_relative_improvement.pdf)

### Figure 3. Training seed variability

![Training seed variability](figures/03_seed_variability.png)

[Vector PDF](figures/03_seed_variability.pdf)

### Figure 4. Per-video improvement distribution

![Per-video improvement distribution](figures/04_per_video_distribution.png)

[Vector PDF](figures/04_per_video_distribution.pdf)

### Figure 5. Cross-seed video consistency

![Cross-seed video consistency](figures/05_cross_seed_video_consistency.png)

[Vector PDF](figures/05_cross_seed_video_consistency.pdf)

### Figure 6. Accuracy-temporal tradeoff

![Accuracy-temporal tradeoff](figures/06_accuracy_temporal_tradeoff.png)

[Vector PDF](figures/06_accuracy_temporal_tradeoff.pdf)

### Figure 7. Aggregation sensitivity

![Aggregation sensitivity](figures/07_aggregation_comparison.png)

[Vector PDF](figures/07_aggregation_comparison.pdf)

## 10. Numerical Validation

All six evaluation runs underwent file integrity, protocol,
coverage and independent numerical validation.

| Validation stage | Result |
|---|---:|
| Original file checksums | 84 passed |
| CSV schema checks | 78 passed |
| Copied file checksums | 84 passed |
| Protocol and coverage checks | 1,455 passed |
| Independent numerical checks | 93,401 passed |
| Final artifact organization checks | 180 passed |
| Published artifact checksums | 34 passed |

The spatial baseline metric values were identical across
all six runs.

The independent audit recomputed aggregation statistics
and paired comparisons from stored frame and transition
metric records. It did not independently recompute pixel-level
metrics from dense predictions.

## 11. Experiment Provenance

| Experiment | Metadata | Configuration |
|---|---|---|
| V1 seed 0 | [Metadata](provenance/v1_seed0/run_metadata.json) | [Configuration](provenance/v1_seed0/config_snapshot.yaml) |
| V1 seed 1 | [Metadata](provenance/v1_seed1/run_metadata.json) | [Configuration](provenance/v1_seed1/config_snapshot.yaml) |
| V1 seed 2 | [Metadata](provenance/v1_seed2/run_metadata.json) | [Configuration](provenance/v1_seed2/config_snapshot.yaml) |
| V2 seed 0 | [Metadata](provenance/v2_seed0/run_metadata.json) | [Configuration](provenance/v2_seed0/config_snapshot.yaml) |
| V2 seed 1 | [Metadata](provenance/v2_seed1/run_metadata.json) | [Configuration](provenance/v2_seed1/config_snapshot.yaml) |
| V2 seed 2 | [Metadata](provenance/v2_seed2/run_metadata.json) | [Configuration](provenance/v2_seed2/config_snapshot.yaml) |

The original run metadata preserves checkpoint identities,
environment details, runtime settings, Git provenance and
the embedded 14-file output inventory for each experiment.

Evaluation source revisions:

- V1 seeds 0-2: 72b7b5d48a0731f3cf8789d53088b9d46278594d
- V2 seed 0: 18da4c634d31810348a707396b1a3785e538923a
- V2 seeds 1-2: ff57c5b09a81a99cad6c4014c2380a78c4ce25d7

Raw evaluation outputs are retained separately and are not
included in this compact Git publication.

## 12. Analysis Tables

- [seed_results.csv](tables/seed_results.csv): Individual seed results.
- [three_seed_summary.csv](tables/three_seed_summary.csv): Three-seed descriptive statistics.
- [version_comparison.csv](tables/version_comparison.csv): V1 versus V2 comparison.
- [primary_comparison.csv](tables/primary_comparison.csv): Observation-weighted comparison.
- [video_weighted_comparison.csv](tables/video_weighted_comparison.csv): Equal-video-weight comparison.
- [per_video_results.csv](tables/per_video_results.csv): Individual video and seed results.
- [per_video_improvement.csv](tables/per_video_improvement.csv): Per-seed video improvement counts.
- [video_seed_consistency.csv](tables/video_seed_consistency.csv): Cross-seed improvement consistency.

## 13. Reproducibility

Verify the published research artifacts from the repository root:

    cd docs/common_evaluation/final_results
    shasum -a 256 -c SHA256SUMS.txt
    cd ../../..

With the original six evaluation output directories available
under results/common_evaluation, run:

    python scripts/audit_official_results.py
    python scripts/analyze_official_results.py
    python scripts/plot_official_results.py

The original DHF1K dataset and model checkpoints are required
to repeat full model inference, but are not required to inspect
the published analysis tables and figures.

### Standalone figure reproduction

All seven research figures can be regenerated directly from
the published analysis tables without the original evaluation
records, DHF1K videos or trained model checkpoints.

With NumPy, pandas and Matplotlib installed, run from the
repository root:

    python scripts/plot_official_results.py --published

The regenerated PNG and PDF files are saved under:

    results/common_evaluation/reproduced_figures/

Custom input and output directories are also supported:

    python scripts/plot_official_results.py --input-dir PATH --output-dir PATH

The verified publication artifacts are protected from accidental
overwriting by the plotting CLI.

Figure appearance may vary slightly across Matplotlib versions,
font installations and rendering environments.

## 14. Limitations

- Results are based on the official DHF1K validation split.
- The transition from 8-frame V1 training clips to 32-frame
  V2 training clips was informed by results on official DHF1K
  validation videos 601-700. The same validation split was used
  for the final comparison, so the results are not independent
  held-out test estimates.
- The internal temporal training validation split is clip-based
  and is not explicitly guaranteed to be video-disjoint.
- Only three temporal training seeds were evaluated.
- The observed temporal error reduction exceeds the project's
  30% reduction target relative to its own spatial baseline,
  but does not establish achievement against an external baseline.
- Reported seed statistics are descriptive, not significance tests.
- The spatial baseline is SALICON-pretrained rather than
  DHF1K-fine-tuned.
- NSS, AUC-Judd (AUC-J), sAUC and TCC were not calculated
  in the six final continuous evaluation runs.
- Scene-cut recovery was not evaluated within these six runs.
- Boundary refinement and external video saliency baselines
  are outside the scope of this comparison.
- Android deployment performance is not established by these results.
- Differences in training configuration prevent attribution
  of all V2 improvements exclusively to longer clips.

## 15. Conclusion

The common evaluation establishes a reproducible comparison
between spatial-only saliency and motion-aware temporal saliency.

Relative to the spatial baseline, Temporal V2 achieves
a 66.14% reduction in normalized motion-compensated temporal
error, a 62.77% reduction in raw motion-compensated temporal
error, a 9.99% improvement in CC and a 6.29% reduction in KL
divergence.

All four improvements are consistent across the three evaluated
V2 seeds. SIM and MSE do not improve consistently across seeds
and are therefore excluded from the headline improvement claims.

The selection of V2 was informed by results on official DHF1K
validation videos 601-700. These findings should therefore be
interpreted as validation-set results.

These results support selecting Temporal V2 for subsequent
boundary refinement and system integration, subject to further
independent testing and deployment validation.

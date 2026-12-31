# Motion-Compensated Temporal Correlation

## 1. Definition

Temporal Correlation Coefficient (TCC) is defined in this
project as the Pearson correlation between the current
predicted saliency map and the motion-compensated previous
predicted saliency map.

For transition t-1 to t:

    TCC_t = Pearson(P_t[M_t], W(P_(t-1), F_t)[M_t])

where:

- P_t is the current predicted saliency map.
- P_(t-1) is the previous predicted saliency map.
- F_t is the current-to-previous optical flow.
- W is the existing bilinear motion compensation operator.
- M_t is the shared valid-pixel mask.

Pearson correlation is calculated after subtracting the
mean of each vector over valid pixels.

The correlation range is [-1, 1].

## 2. Ground-Truth Reference

The same calculation is applied to consecutive ground-truth
saliency maps:

    GT_TCC_t = Pearson(G_t[M_t], W(G_(t-1), F_t)[M_t])

Ground-truth TCC provides a reference for the temporal
correlation observed in annotated saliency maps.

It is not a theoretical upper bound or a model performance
improvement metric.

## 3. Evaluation Resolution and Motion

All saliency maps are evaluated on the existing 48 x 64
temporal evaluation grid.

The implementation reuses the existing Farneback optical
flow, current-to-previous flow convention, motion warp,
geometric validity mask and photometric validity mask.

The photometric threshold remains 0.1.

Pearson correlation is calculated using float64 arithmetic
over the selected pixels.

No additional per-frame mean normalization is required
because Pearson correlation is invariant to positive
affine transformations.

## 4. Transition Exclusions

TCC and GT TCC inherit the existing temporal exclusions:

- Detected scene cuts.
- Missing optical flow.
- No geometrically valid pixels.
- No photometrically valid pixels.
- Insufficient valid pixels under the configured threshold.

Additional correlation-specific exclusions are:

- Fewer than two valid pixels.
- Constant maps over the selected correlation support.
- Missing ground-truth maps for GT TCC.

Undefined correlations are recorded as missing values,
not zero.

Prediction TCC and ground-truth TCC have independent
validity statuses. Their exclusions do not invalidate
otherwise valid motion-compensated error measurements.

## 5. Aggregation

The primary TCC statistic is the arithmetic mean across
valid consecutive-frame transitions.

An equal-weighted mean of per-video means is also reported.

Valid counts, skipped counts and valid fractions are
reported independently for each metric.

Paired prediction TCC comparisons use transitions valid
for both models.

Absolute correlation differences are reported rather
than percentage improvements.

Ground-truth TCC is reported as a reference only.

The existing temporal comparison coverage table describes
shared motion-compensated error support. TCC-specific
support is available through metric-specific aggregation
and paired comparison counts.

## 6. Interpretation

Higher TCC indicates stronger motion-compensated temporal
correlation. It does not independently establish better
saliency accuracy or perceptual quality.

TCC should be interpreted alongside spatial accuracy,
fixation accuracy, motion-compensated errors and the
ground-truth correlation reference.

## 7. Extended Evaluation

The extended protocol uses official DHF1K validation
videos 601-700 with continuous full-video inference.

The original V2 checkpoints and inference settings
are retained for seeds 0, 1 and 2.

The additional fixation metrics are NSS, fixation ROC-AUC
and custom cross-video shuffled AUC.

Fixation ROC-AUC is not claimed to be an exact reproduction
of the official AUC-Judd implementation.

The configured fixation directory is "fixation".
Its actual annotation coverage must be verified during
dataset evaluation.

The extended evaluation uses separate configurations and
output directories to preserve previously published results.

## 8. Validation Status

The implementation passed 12 mathematical unit tests and
11 TCC integration tests.

The complete video evaluation regression suite ran
559 tests: 558 passed, zero failed and one was skipped.

These tests establish synthetic correctness and regression
compatibility. Real DHF1K TCC and fixation results remain
pending.

The transition record schema now contains 24 columns
instead of 18. Historical CSV artifacts are unchanged.
The current transition validator expects the new schema.

## 9. End-to-End Validation

All three trained V2 checkpoints passed the combined
fixation and TCC synthetic runner smoke test.

A total of 72 checks passed, covering inference,
metric validity, transition exclusions, aggregation,
ground-truth consistency, CSV export and metadata.

The output schema version is 1.1.

Synthetic metric values are not DHF1K research results.

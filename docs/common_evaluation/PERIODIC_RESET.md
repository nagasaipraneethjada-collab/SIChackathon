# Periodic Recurrent-State Reset

## 1. Motivation

The temporal model was trained using 8-frame clips.
Person 2's diagnostic experiments indicate that prolonged
recurrent inference can cause accuracy degradation.

Periodic recurrent-state reset is an inference-only
intervention intended to limit long-sequence drift.

No retraining or checkpoint modification is required.

## 2. Configuration

The optional configuration parameter is:

```yaml
inference:
  reset_every_frames: 16
```

Supported values:

- null or omitted: original continuous inference
- Positive integer: periodic recurrent-state reset
- 16: reset after every 16 processed frames
- 32: reset after every 32 processed frames

Invalid values, including zero, negative integers,
booleans and floating-point values, are rejected.

## 3. Reset semantics

The reset interval is measured from the most recent
video-start, scene-cut or periodic reset.

Without scene cuts:

- K=16: resets before frames 17, 33, 49, ...
- K=32: resets before frames 33, 65, 97, ...

Actual scene cuts take priority over periodic resets
and restart the reset schedule.

Video boundaries restart the schedule independently.

Only temporal recurrent hidden state is cleared.
Frame identity and sequential inference are preserved.

Periodic resets do not:

- Modify trained weights
- Modify spatial predictions
- Introduce artificial scene cuts
- Reset shared optical flow
- Remove consecutive-frame transitions
- Exclude transitions from temporal metrics

Existing temporal validity masks remain unchanged.

## 4. Official evaluation protocol

Dataset: DHF1K official validation videos 601-700.

All available frames are evaluated sequentially.

The original spatial and temporal checkpoints,
preprocessing, motion estimation, scene detection,
metric definitions and aggregation remain unchanged.

Evaluated variants:

| Variant | Reset interval |
|---------|----------------|
| Spatial-only | Not applicable |
| Original temporal | null |
| Periodic temporal | 16 |
| Periodic temporal | 32 |

Each temporal variant uses training seeds 0, 1 and 2.

Frame metrics:

- CC
- SIM
- KL
- MSE

Temporal metrics:

- Raw motion-compensated temporal error
- Mean-normalized motion-compensated temporal error

Fixation metrics and scene-cut recovery evaluation
remain disabled in these official configurations.

## 5. Configuration files

Original continuous configurations:

- configs/video_evaluation_official_seed0.yaml
- configs/video_evaluation_official_seed1.yaml
- configs/video_evaluation_official_seed2.yaml

Periodic configurations:

- configs/video_evaluation_official_reset16_seed0.yaml
- configs/video_evaluation_official_reset16_seed1.yaml
- configs/video_evaluation_official_reset16_seed2.yaml
- configs/video_evaluation_official_reset32_seed0.yaml
- configs/video_evaluation_official_reset32_seed1.yaml
- configs/video_evaluation_official_reset32_seed2.yaml

The original continuous configurations are unchanged.

Separate output directories protect previous results:

- results/common_evaluation/official_dhf1k
- results/common_evaluation/official_reset16
- results/common_evaluation/official_reset32

## 6. Reset metadata

run_metadata.json contains runtime.recurrent_reset.

This records the configured interval, scheduling strategy,
video-start reset count, scene-cut reset count,
periodic reset count and exact periodic reset frame
indices for each video.

Existing CSV schemas remain unchanged.

## 7. Validation evidence

Local validation completed on 2026-12-26:

- Configuration and scheduling checks: 25 passed
- Actual trained checkpoint checks: 69 passed
- Official configuration consistency checks: 75 passed
- CLI dry runs: 6 passed
- New permanent regression tests: 17 passed
- Full regression suite: 530 tests
- Passed: 529
- Failed: 0
- Skipped: 1 (CUDA unavailable)
- Full regression duration: 90.271 seconds
- Python compilation: PASS
- Git diff validation: PASS

All three trained temporal checkpoints were tested
using controlled synthetic inputs.

Periodic reset predictions matched fresh recurrent
predictions within absolute tolerance 1e-6 on the
controlled inputs.

Spatial predictions remained identical.

Scene-cut priority, video boundaries, transition
eligibility and saved metadata were also verified.

## 8. Recommended pilot evaluation

From the repository root, using the existing environment,
dataset and trained checkpoints:

```bash
python -m evaluation.video.cli \
    --config configs/video_evaluation_official_reset16_seed0.yaml \
    --device auto \
    --max-videos 2 \
    --max-frames-per-video 100 \
    --run-id pilot_reset16_seed0 \
    --progress-every 50
```

```bash
python -m evaluation.video.cli \
    --config configs/video_evaluation_official_reset32_seed0.yaml \
    --device auto \
    --max-videos 2 \
    --max-frames-per-video 100 \
    --run-id pilot_reset32_seed0 \
    --progress-every 50
```

Inspect frame coverage, transition coverage, reset metadata
and metric summaries before launching full evaluations.

## 9. Full evaluation

Example for K=16, seed 0:

```bash
python -m evaluation.video.cli \
    --config configs/video_evaluation_official_reset16_seed0.yaml \
    --device auto \
    --run-id official_reset16_seed0 \
    --progress-every 500
```

Change the reset interval and seed in both the
configuration filename and run ID for other variants.

Use the same dataset, hardware and software environment
as the original continuous evaluation whenever possible.

Preserve all original and periodic evaluation outputs.

## 10. Limitations

Synthetic validation establishes implementation correctness
under the tested conditions, not real-video accuracy gains.

The periodic variants have not yet been evaluated on
the full DHF1K validation split.

No CC, SIM, KL or temporal-error improvement is claimed
for periodic reset until actual evaluation is complete.

The reset interval is an inference hyperparameter.
Any interval selected using validation results must be
reported as validation-based model selection.

Longer-clip retraining is a separate intervention and
must be evaluated independently.

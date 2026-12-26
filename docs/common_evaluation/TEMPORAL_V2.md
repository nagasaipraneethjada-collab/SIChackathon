# Temporal V2 Continuous Evaluation

## 1. Motivation

The original temporal model was trained on 8-frame clips.
Person 2 reported recurrent-state drift during longer
continuous inference.

Temporal V2 uses 32-frame training clips to address
this limitation.

The periodic reset implementation remains available
as an independent inference-only fallback.

## 2. Checkpoint provenance

Version: temporal V2
Training seed: 0
Source branch: feature/temporal-model

Source commit:
314506e4e06e8ead6aaaf532dc802c4c2a7736f9

Source checkpoint:
docs/temporal_v2/weights/temporal_spatial_v2_seed0.pth

Local checkpoint:
checkpoints/temporal_v2/temporal_spatial_v2_seed0.pth

File size: 5405027 bytes

SHA-256:
93fe50c227514b403e0d7077b4ac6fc42f2b4b3ff9d551d629da78e28dd5ae2a

## 3. Reported training recipe

Provided by Person 2:

- Training video pool: DHF1K videos 1-600
- Training clip length: 32
- Temporal loss weight: 5
- Batch size: 1
- Training epochs: 2
- Hidden channels: 64
- Frozen spatial model
- Best checkpoint selected using internal validation

Checkpoint metadata confirms:

- Best epoch: 2
- Internal validation score: 2.318363547340184

The full training recipe has not been independently
reproduced by Person 1.

## 4. Compatibility verification

V1 and V2 use identical architecture state_dict keys,
tensor shapes and tensor data types.

All V2 checkpoint tensors are finite.

Verified model parameter count: 1310193.

All 284 spatial state_dict tensors exactly match
the exported SALICON spatial reference model.

Of the 10 temporal state_dict tensors, 8 differ
between V1 seed 0 and V2 seed 0.

The existing temporal adapter and common evaluation
runner require no production code changes.

## 5. Official evaluation protocol

Configuration:
configs/video_evaluation_official_v2_seed0.yaml

Dataset: DHF1K
Split: official_validation
Videos: 601-700
Frame stride: 1
Frame limit: none
Video limit: none
Precision: float32

Periodic reset: disabled
Video-start reset: enabled
Scene-cut reset: enabled

Models:

- spatial_salicon
- spatial_temporal (V2 seed 0)

Frame metrics:

- CC
- SIM
- KL
- MSE

Temporal metrics:

- Raw motion-compensated temporal error
- Mean-normalized motion-compensated temporal error

Fixation metrics and scene-cut recovery evaluation
remain disabled, consistent with the V1 official runs.

The original V1 protocol is preserved except for the
temporal checkpoint, experiment identity, output
directory and explicit null periodic reset setting.

Output directory:
results/common_evaluation/official_v2_dhf1k

## 6. Local validation

Completed on 2026-12-26:

- Source commit verification: PASS
- Source checkpoint checksum: PASS
- Local checkpoint checksum: PASS
- Checkpoint compatibility: 12 checks passed
- Trained checkpoint regression: 8 tests passed
- V2 strict model loading: PASS
- V2 synthetic inference: PASS
- Official configuration: 10 checks passed
- CLI dry run: PASS
- Full regression: 532 tests
- Passed: 531
- Failed: 0
- Skipped: 1 (CUDA unavailable)

## 7. Recommended pilot

Run from the repository root using the existing
common-evaluation environment and dataset.

```bash
python -m evaluation.video.cli \
    --config configs/video_evaluation_official_v2_seed0.yaml \
    --device auto \
    --max-videos 2 \
    --max-frames-per-video 100 \
    --run-id pilot_v2_seed0 \
    --progress-every 50
```

Verify checkpoint metadata, frame coverage,
transition coverage and zero periodic resets.

## 8. Full continuous evaluation

```bash
python -m evaluation.video.cli \
    --config configs/video_evaluation_official_v2_seed0.yaml \
    --device auto \
    --run-id official_v2_seed0 \
    --progress-every 500
```

Use the same dataset, hardware and software
environment as the original V1 evaluation.

Preserve all V1 results.

## 9. Limitations and pending work

V2 synthetic inference validation does not establish
improved full-video accuracy or temporal stability.

At initial seed-0 integration, full continuous DHF1K evaluation was pending.

Seeds 1 and 2 were pending at initial integration. See Section 10 for the completed integration.

Reported clip-based diagnostic results are not
directly interchangeable with continuous evaluation.

No final accuracy or temporal-error improvement
is claimed until the official results are verified.

Periodic reset experiments remain available but are no longer planned for the current evaluation.


## 10. Three-seed integration

Updated: 2026-12-27

Person 2 reported successful V2 seed-0 continuous
evaluation and resolution of long-sequence drift.
Numerical result verification remains pending.

The K=16 and K=32 periodic reset experiments are
no longer planned. Their implementation is retained.

### Checkpoint provenance

Source branch: feature/temporal-model

Pinned source commit:
2074fa838fdaa9ed59704ecbf58a2b514a8e2587

The original V2 seed-0 checkpoint is unchanged.

Seed 1:

- Source: docs/temporal_v2/weights/temporal_spatial_v2_seed1.pth
- Local: checkpoints/temporal_v2/temporal_spatial_v2_seed1.pth
- Size: 5405927 bytes
- SHA-256: 38603081740b8c490eac7408f0a093c1a99151065e40fb6b4eb53f794ab05590
- Best epoch: 2
- Internal validation score: 2.3306289582899256

Seed 2:

- Source: docs/temporal_v2/weights/temporal_spatial_v2_seed2.pth
- Local: checkpoints/temporal_v2/temporal_spatial_v2_seed2.pth
- Size: 5405927 bytes
- SHA-256: 55c88b273d90d080f62f6a48cae04866f0e7529d427d2dec8526c0b3daa61cda
- Best epoch: 2
- Internal validation score: 2.340815448072941

### Compatibility validation

Both new checkpoints passed:

- Source and local SHA-256 verification
- Strict checkpoint loading
- Architecture key, shape and dtype verification
- Finite tensor verification
- Exact equality of all 284 spatial tensors
- Hidden channel count: 64
- Model parameter count: 1310193
- Frozen inference parameters
- Distinct temporal weights across seeds
- End-to-end synthetic inference

### Official configurations

- configs/video_evaluation_official_v2_seed0.yaml
- configs/video_evaluation_official_v2_seed1.yaml
- configs/video_evaluation_official_v2_seed2.yaml

Seeds 1 and 2 differ from the seed-0 configuration
only in experiment identity and checkpoint path.

All three configurations use continuous inference,
with periodic resets disabled and video-start and
scene-cut resets enabled.

All other evaluation settings remain identical.

### Regression validation

- Integration checks: 54 passed
- Trained checkpoint tests: 12 passed
- Full regression tests: 536
- Passed: 535
- Failed: 0
- Skipped: 1 (CUDA unavailable)
- Regression duration: 106.958 seconds
- Python compilation: PASS
- Configuration dry runs: PASS
- Git diff check: PASS

No production inference code changes were required.

### Full evaluation commands

```bash
python -m evaluation.video.cli --config configs/video_evaluation_official_v2_seed1.yaml --device auto --run-id official_v2_seed1 --progress-every 500

python -m evaluation.video.cli --config configs/video_evaluation_official_v2_seed2.yaml --device auto --run-id official_v2_seed2 --progress-every 500
```

Output directories:

- results/common_evaluation/official_v2_dhf1k/official_v2_seed1
- results/common_evaluation/official_v2_dhf1k/official_v2_seed2

Existing seed-0 and V1 results must be preserved.

Full evaluation of seeds 1 and 2 and independent
verification of all three V2 result sets remain pending.
Synthetic validation establishes compatibility,
not real-world performance improvement.

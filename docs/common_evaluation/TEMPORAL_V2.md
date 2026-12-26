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

Full continuous DHF1K evaluation is pending.

Seeds 1 and 2 are pending.

Reported clip-based diagnostic results are not
directly interchangeable with continuous evaluation.

No final accuracy or temporal-error improvement
is claimed until the official results are verified.

Periodic reset experiments remain available but
are deprioritized pending V2 continuous results.

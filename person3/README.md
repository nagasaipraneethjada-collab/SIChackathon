# Person 3 - Boundary Refinement and CPU Optimization

## Contributions

- DAVIS dataset loader with boundary and validity masks.
- Hybrid Sobel and Canny edge detection.
- Lightweight boundary refinement network (5,890 parameters).
- BCE and Dice loss implementation.
- Evaluation metrics implementation.
- Integration with the trained spatial-temporal ONNX model.
- Continuous video inference with optical flow and temporal memory.
- CPU inference optimization using single-thread execution.

## Environment

- Windows
- ASUS VivoBook 16
- Intel Core Ultra 5
- 16 GB RAM
- Python 3.12
- PyTorch CPU
- ONNX Runtime CPU
- OpenCV
- NumPy
- Pillow
- Matplotlib

## Dataset

DAVIS full-resolution dataset:

- Training: 60 sequences, 4,209 frames.
- Validation: 30 sequences, 1,999 frames.

Place or link the DAVIS dataset at:

    person3/data/DAVIS/

The dataset is excluded from Git.

## Team Model

The implementation uses the trained ONNX model at:

    docs/temporal_v2/temporal_spatial_stream_v2.onnx

Input resolution: 192 x 256.

## Running the Implementation

Run the following commands from the repository root:

    python person3/models/inspect_team_model.py
    python person3/datasets/davis_dataset.py
    python person3/models/video_inference.py

The video inference script generates a comparison video
and benchmark CSV inside person3/results/.

## Preliminary CPU Benchmark

Test sequence: DAVIS blackswan, 50 frames.

| Metric | Baseline | Previous optimized | Latest optimized |
| --- | --- | --- | --- |
| Optical flow (ms) | 13.86 | 7.97 | 13.95 |
| Team inference (ms) | 12.36 | 3.81 | 6.53 |
| Edge detection (ms) | 3.68 | 1.34 | 1.85 |
| Refinement (ms) | 232.40 | 21.49 | 40.31 |
| Total latency (ms) | 300.34 | 59.24 | 104.58 |
| Processing FPS | 3.33 | 16.88 | 9.56 |

The latest run achieved approximately 2.87x speedup
and 65.2% latency reduction compared with the baseline.

The best observed processing speed was 16.88 FPS.
These are preliminary individual runs, not averaged
results from a controlled repeated benchmark.

## Current Status

- Dataset loading: verified.
- ONNX model loading: verified.
- Continuous video inference: verified.
- CPU optimization: implemented and tested.
- Boundary refinement network: implemented but untrained.
- Accuracy improvement: not yet established.
- DHF1K evaluation: pending.
- Android performance testing: pending.

## Author

Sai Tejas - Person 3

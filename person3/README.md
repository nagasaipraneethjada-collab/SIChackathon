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

Custom input and output directories can be specified:

    python person3/models/video_inference.py --frames-dir PATH_TO_FRAMES --results-dir PATH_TO_RESULTS

The trained integrated pipeline was also smoke-tested successfully using
20 frames extracted from the repository demo video. This test verifies
runtime execution, not boundary accuracy.

## Optional Scene-Cut Handling

Enable online hard-cut detection using:

    python person3/models/video_inference.py --scene-cuts --results-dir results/person3_scene_cuts

The detector uses HSV histogram distance with a threshold of 0.5.
Detected cuts reset temporal memory and suppress cross-scene optical flow.
The default mode preserves the original inference protocol.

Both modes successfully processed 20 synthetic frames.
The enabled mode detected both expected cuts at frames 8 and 15.
This is a controlled smoke test, not a real-world detection benchmark.
Historical training and benchmark results remain unchanged.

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


## Preliminary DAVIS Boundary Refinement Results

| Metric | Without refinement | With refinement |
| --- | --- | --- |
| Boundary F-score | 0.197031 | 0.388563 |
| IoU | 0.183690 | 0.359993 |

- Training: 100 frames from 5 videos.
- Validation: 30 frames from 3 separate videos.
- Training: 3 epochs, Adam, learning rate 0.001, seed 42.
- Resolution: 192 x 256.
- Boundary tolerance: 2 pixels.
- Boundary mask threshold: 0.5.
- Frozen spatial-temporal ONNX model.

Boundary F-score improved on 26 of 30 frames.
IoU improved on 21 of 30 frames but decreased on average for bmx-trees.

This is a preliminary binary foreground experiment, not a full DAVIS benchmark.
The earlier CPU benchmark was measured before refiner training.

To reproduce the pilot:

    python person3/models/train_refinement_pilot.py

Weights and per-frame results are in `person3/results/training_pilot/`.

## Current Status

- Dataset loading: verified.
- ONNX model loading: verified.
- Continuous video inference: verified.
- CPU optimization: implemented and tested.
- Boundary refinement network: trained and evaluated on a preliminary DAVIS subset.
- Preliminary boundary F-score and IoU improvements established on 30 validation frames.
- DHF1K evaluation: pending.
- Android performance testing: pending.

## Author

Sai Tejas - Person 3

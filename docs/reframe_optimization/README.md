
# Spatial-Temporal Saliency Fusion for Stable Video Reframing

## 1. Overview

This experiment investigates a downstream video reframing
failure identified in the original spatial-temporal video
saliency demonstration.

The objective is to improve vertical crop localization while
preserving temporal stability, without retraining or modifying
the existing saliency models.

This work is an additional application-level experiment for
the Motion-Aware Temporal and Boundary-Consistent Video
Saliency Detection project.

## 2. Problem Identification

The original reframing algorithm uses a saliency-weighted
horizontal centroid with cubic weighting.

    weights = saliency ** 3

Although this emphasizes highly salient regions, it can
produce incorrect crop placement when the dominant saliency
peak corresponds to a distracting object.

In DHF1K video 601, both the spatial and temporal predictions
assign substantial saliency to paint containers rather than
the primary drawing activity.

The original temporal method produces a stable crop but
retains only 0.8310% of annotated fixation pixels on average
over the evaluated clip.

This demonstrates that temporal stability alone does not
guarantee accurate crop localization.

## 3. Proposed Reframing Method

The proposed method combines spatial and temporal predictions
using per-frame unit-mass normalization.

For spatial prediction S and temporal prediction T:

    S_normalized = S / sum(S)
    T_normalized = T / sum(T)

The fused saliency distribution is:

    F = 0.80 * S_normalized + 0.20 * T_normalized

The horizontal crop center is calculated using a linear
saliency-weighted centroid.

    center_x = sum(F * x) / sum(F)

The crop width is determined by the target aspect ratio:

    crop_width = round(frame_height * 9 / 16)

The horizontal crop position is constrained to the valid
image boundaries.

Temporal crop smoothing uses an exponential moving average:

    left_t = 0.15 * raw_left_t + 0.85 * left_(t-1)

The smoothing state is reset at detected scene cuts.

### Final Configuration

| Parameter | Value |
|---|---|
| Spatial fusion weight | 0.80 |
| Temporal fusion weight | 0.20 |
| Saliency normalization | Unit mass per frame |
| Centroid exponent | 1 |
| EMA coefficient | 0.15 |
| Scene-cut reset | Enabled |
| Target aspect ratio | 9:16 |
| Model retraining | None |
| Checkpoint modification | None |

## 4. Model Provenance

The experiment uses the existing trained spatial model and
the seed-0 temporal V2 checkpoint.

Spatial architecture:
MobileNetV3-Small encoder with lightweight saliency decoder.

Temporal architecture:
Motion-aware ConvGRU with optical-flow-guided state alignment
and scene-cut resets.

Spatial checkpoint:

    docs/spatial_v1/weights/spatial_model_v1.pth

SHA-256:

    4269c9361cbfb1f8d4325e6dcc9ec6ccf121ecb2da9be92c338bd1e5ef8d88c1

Temporal checkpoint:

    docs/temporal_v2/weights/temporal_spatial_v2_seed0.pth

SHA-256:

    93fe50c227514b403e0d7077b4ac6fc42f2b4b3ff9d551d629da78e28dd5ae2a

Both checkpoints were verified before inference.

The experiment was developed from the team's develop branch
at commit fadc9a8 in an isolated Git worktree.

## 5. Experimental Protocol

### 5.1 Development Videos

Three DHF1K validation videos were used for diagnostic
analysis and method selection:

- Video 601: drawing activity.
- Video 603: beekeeping.
- Video 608: cat and fish pond.

The first 240 frames of each video were evaluated.

Total development frames: 720.

The diagnostic experiments compared:

- Cubic, squared and linear saliency centroids.
- Maximum integrated saliency windows.
- Exponential moving average smoothing.
- Spatial-temporal fusion weights from 0.0 to 1.0.
- Spatial-temporal prediction disagreement.

The 80:20 fusion configuration was selected before the
additional 47-video validation.

### 5.2 Additional Validation

The broader validation uses DHF1K videos 601 through 650,
excluding development videos 601, 603 and 608.

| Property | Value |
|---|---:|
| Videos | 47 |
| Frames per video | 240 |
| Unique frames | 11,280 |
| Configurations | 6 |
| Video-method comparison rows | 282 |
| Frame-method trajectory rows | 67,680 |
| Detected scene cuts | 21 |
| Videos containing detected cuts | 7 |

This is a separate video subset from the three development
examples, but remains part of the official DHF1K validation
partition. It is not an independent test-set evaluation.

### 5.3 Compared Configurations

| ID | Configuration |
|---|---|
| A | Original spatial cubic centroid |
| B | Original temporal cubic centroid |
| C | Spatial linear centroid with EMA |
| D | 90:10 spatial-temporal fusion with EMA |
| E | 80:20 spatial-temporal fusion with EMA |
| F | Temporal linear centroid with EMA |

All configurations use identical source frames, annotations
and crop dimensions.

Ground-truth annotations are used only for evaluation,
not for determining crop positions.

## 6. Evaluation Metrics

### Fixation Coverage

The fraction of positive ground-truth fixation pixels
retained within the selected crop.

Higher values indicate better retention of annotated
visual attention.

### Ground-Truth Saliency Coverage

The fraction of ground-truth saliency mass retained
within the selected crop.

Higher values are better.

### Crop Jitter

The mean absolute difference in horizontal crop position
between consecutive frames.

Measured in pixels per frame transition.

Transitions into detected scene cuts are excluded.

Lower values indicate greater temporal stability.

### Tracking Error

The mean absolute horizontal distance between the
predicted crop position and a reference crop obtained
using the cubic centroid of the ground-truth saliency map.

Measured in pixels.

Detected scene-cut frames are excluded.

This is a custom reference-centroid error, not an official
DHF1K tracking benchmark.

### Aggregation

The reported summary values are arithmetic means of
per-video metric values.

## 7. Additional Validation Results

The following results summarize the 47 additional videos.

| Configuration | Fixation coverage (%) | GT coverage (%) | Jitter | Tracking error |
|---|---:|---:|---:|---:|
| A: Spatial cubic | 79.5315 | 79.0648 | 8.2515 | 47.0030 |
| B: Temporal cubic | 82.0483 | 81.7263 | 1.9126 | 42.5896 |
| C: Spatial + EMA | 81.6382 | 81.0855 | 1.1367 | 42.7010 |
| D: 90:10 fusion | 81.8079 | 81.3025 | 1.0541 | 42.1827 |
| E: 80:20 fusion | 81.9562 | 81.4758 | 0.9745 | 41.7941 |
| F: Temporal + EMA | 81.4361 | 81.0678 | 0.5507 | 43.0220 |

### Primary Findings

The selected 80:20 fusion configuration achieves:

- 88.19% lower mean jitter than original spatial reframing.
- 49.05% lower mean jitter than original temporal reframing.
- 2.42 percentage points higher fixation coverage than
  original spatial reframing.
- Approximately 0.09 percentage points lower fixation
  coverage than original temporal reframing.
- Lowest mean tracking error among the six configurations.
- Highest median fixation coverage of approximately 89.63%.

The original temporal method achieves the highest mean
fixation coverage.

Temporal linear centroid with EMA achieves the lowest
mean crop jitter.

The selected fusion configuration represents a compromise
between coverage, stability and tracking error rather
than a universally optimal method.

## 8. Paired Per-Video Comparison

Number of videos improved by the selected fusion method:

| Metric | vs Spatial | vs Temporal | vs Spatial + EMA |
|---|---:|---:|---:|
| Fixation coverage | 38/47 | 25/47 | 24/47 |
| GT saliency coverage | 38/47 | 21/47 | 27/47 |
| Crop jitter | 47/47 | 39/47 | 47/47 |
| Tracking error | 31/47 | 27/47 | 29/47 |

No ties were observed under the comparison tolerance
of 1e-8.

## 9. Development Demonstration Results

### Fixation Coverage (%)

| Video | Original spatial | Original temporal | Corrected fusion |
|---|---:|---:|---:|
| 601 | 4.2509 | 0.8310 | 82.5041 |
| 603 | 56.8514 | 87.4732 | 75.0807 |
| 608 | 72.1252 | 87.8394 | 89.8107 |

### Crop Jitter (px/frame)

| Video | Original spatial | Original temporal | Corrected fusion |
|---|---:|---:|---:|
| 601 | 1.3500 | 0.4251 | 0.1153 |
| 603 | 6.9320 | 1.0895 | 0.5768 |
| 608 | 12.2052 | 2.4392 | 0.9761 |

Video 601 demonstrates substantial improvement in crop
localization, although complete retention of the active
drawing hand is not guaranteed.

Video 603 demonstrates a fixation-coverage regression
relative to the original temporal method, despite
improved crop stability.

Video 608 demonstrates improved fixation coverage and
reduced jitter relative to both original methods.

These three videos were used during method development.
Their results must not be presented as independent
validation evidence.

## 10. Demonstration Videos

The demos directory contains:

- corrected_601.mp4
- corrected_603.mp4
- corrected_608.mp4

Each demonstration contains three comparison rows:

1. Original spatial reframing.
2. Original temporal reframing.
3. Corrected 80:20 fusion with EMA.

Each row displays the saliency overlay, crop boundary,
vertical crop, clip-level fixation coverage and jitter.

All three output videos were successfully decoded after
rendering, with exactly 240 frames per video.

The demonstrations use MPEG-4 video encoding because
H.264 conversion tools were unavailable locally.

The demonstration clips contain no detected scene cuts.
Scene-cut handling was exercised in the broader validation.

## 11. Artifact Organization

    docs/reframe_optimization/
        README.md
        SHA256SUMS.txt
        scripts/
            validate_reframing.py
            render_corrected_demo.py
        diagnostics/
            crop_comparison.csv
            crop_summary.csv
            crop_trajectories.csv
            fusion_comparison.csv
            fusion_summary.csv
            fusion_trajectories.csv
            model_disagreement.csv
        validation/
            validation_comparison.csv
            validation_summary.csv
            validation_trajectories.csv
        demos/
            corrected_601.mp4
            corrected_603.mp4
            corrected_608.mp4

## 12. Reproduction Instructions

The validation script requires:

- Existing project Python environment.
- PyTorch with Apple MPS support.
- OpenCV, NumPy and pandas.
- The original spatial and temporal V2 seed-0 checkpoints.
- DHF1K source videos, saliency maps and fixation maps.

The original experiment uses the dataset path:

    ~/Desktop/SIChackathon/data/DHF1K

Adapt this path and the device configuration when
reproducing on another machine.

From the repository root:

    PYTHONPATH=. python -u docs/reframe_optimization/scripts/validate_reframing.py

The script writes results to:

    results/reframe_optimization/validation_47/

A completed-run guard prevents accidental overwriting.

The demonstration renderer additionally requires cached
predictions for the selected development videos.

Expected cache paths:

    results/reframe_optimization/cache/video_601.npz
    results/reframe_optimization/cache/video_603.npz
    results/reframe_optimization/cache/video_608.npz

The caches contain spatial and temporal predictions,
fixation annotations, frame dimensions, crop dimensions,
scene-cut indices and video metadata.

When these caches are available, run:

    PYTHONPATH=. python -u docs/reframe_optimization/scripts/render_corrected_demo.py --video-id 601

The prediction caches and their original generation
procedure are not included as standalone packaged artifacts.

Consequently, the packaged demonstration renderer cannot
regenerate the supplied videos from checkpoints alone.

The existing demonstration videos and saved validation
tables can be inspected without running model inference.

## 13. Verification

The saved validation results were checked for:

- Expected video coverage.
- Expected frame and configuration counts.
- Duplicate record keys.
- Finite numeric values.
- Valid fixation and saliency coverage ranges.
- Valid crop-position bounds.
- Recomputed aggregate metric means.
- Paired per-video improvement counts.

These checks verify saved record integrity and aggregation.

They do not constitute an independent recomputation of
pixel-level metrics from the source annotations.

The supplied artifact checksums can be verified using:

    cd docs/reframe_optimization
    shasum -a 256 -c SHA256SUMS.txt

## 14. Limitations

1. The correction operates at the reframing stage and
   does not repair the underlying temporal saliency model.

2. Only the first 240 frames of each video were evaluated.

3. The experiment uses one trained temporal checkpoint.

4. The additional 47 videos are validation data rather
   than an independent test partition.

5. The fusion method does not improve fixation coverage
   on every video.

6. The fixed vertical crop cannot guarantee retention
   of all relevant subjects in spatially dispersed scenes.

7. EMA smoothing may introduce tracking lag during
   rapid changes in subject position.

8. The additional inference and fusion overhead has
   not been benchmarked.

9. No Android or end-to-end on-device performance claim
   is supported by this experiment.

10. Visual inspection was performed using demonstration
    screenshots. This does not establish full-sequence
    perceptual quality.

11. The packaged renderer depends on external prediction
    caches and local dataset availability.

12. Cross-platform playback compatibility of the
    MPEG-4 demonstration files remains unverified.

## 15. Conclusion

Normalized spatial-temporal fusion combined with linear
centroid localization and cut-aware EMA provides a
practical downstream correction for video reframing.

On 47 additional DHF1K validation videos, the selected
80:20 fusion configuration reduces mean crop jitter by
88.19% relative to original spatial reframing and 49.05%
relative to original temporal reframing.

It retains approximately the same mean fixation coverage
as original temporal reframing while achieving the lowest
mean reference-centroid tracking error among the evaluated
configurations.

The method improves downstream crop selection without
retraining or modifying the existing saliency models.

These results supplement, rather than replace, the
project's published spatial, temporal and boundary
evaluation results.

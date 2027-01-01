
# Motion-Aware Temporal and Boundary-Consistent Video Saliency Detection for On-Device Applications

A lightweight video saliency model (MobileNetV3-Small spatial model plus a motion-compensated ConvGRU temporal module) designed for on-device use.

## Round 2 deliverables

| Item | Where |
| --- | --- |
| Presentation (architecture and implementation) | [Download PowerPoint](docs/Video_Saliency_Round2.pptx) |
| Primary Round 2 demonstration (1:00) | [Download submission video (MP4)](demo_video/Saliency_demo_Round2_Final_Revised.mp4) |
| Extended demonstration (1:59) | [Download extended demonstration (MP4)](demo_video/Saliency_demo_Round2_Final.mp4) |
| Original demo video (1:36, heatmap and auto-crop, spatial vs temporal) | [Download original demonstration (MP4)](demo_video/Saliency_demo.mp4) |
| Code | `models/`, `training/`, `evaluation/`, `motion/`, `scene_detection/` |
| Weights and ONNX model | `docs/spatial_v1/weights/`, `docs/temporal_v2/` |
| Evaluation results | `docs/common_evaluation/final_results/` |
| Corrected reframing demos | `docs/reframe_optimization/demos/` |
| Reframing validation | `docs/reframe_optimization/validation/` |

GitHub may not preview the final video inline. Open the video link and select Download raw file to watch it locally.

To regenerate an original spatial-versus-temporal demo clip, run the following command from the repository root with the virtual environment activated and `PYTHONPATH=.`:

```bash
python evaluation/demo_video.py --video data/DHF1K/video/603.AVI --ckpt docs/temporal_v2/weights/temporal_spatial_v2_seed0.pth --caption "Video 603" --out results/demo_603.mp4
```

This demonstration uses the original cubic-centroid crop localization method. For the corrected 80:20 fusion method, see Portable reframing reproduction below.

## Results (DHF1K official validation videos 601-700, 60,273 frames, continuous inference, 3 seeds)

Temporal V2 versus the spatial-only model:

| Metric | Spatial only | Temporal V2 (mean of 3 seeds) | Change |
| --- | --- | --- | --- |
| CC | 0.3707 | 0.4077 | +10.0% |
| KL (lower is better) | 1.887 | 1.768 | -6.3% |
| Normalised temporal error (lower is better) | 0.1148 | 0.0389 | -66.1% |
| Raw temporal error (lower is better) | 0.0073 | 0.0027 | -62.8% |

CC, KL and both temporal errors improve in all three seeds. SIM and MSE do not improve consistently across seeds and are not claimed. Model size is 5.3 MB (1,310,193 parameters). Scene-cut recovery: 0 frames on hard cuts (8 stitched pairs).

These are validation-set results against our own spatial baseline. The choice of V2 (32-frame training clips) was informed by the same validation videos. NSS, fixation AUC, shuffled AUC and TCC are reported separately (see Status and `docs/common_evaluation/extended_results/`). The DAVIS boundary refinement pilot is reported separately. TASED-Net comparison and on-phone benchmarks remain incomplete.

Full details: `docs/common_evaluation/final_results/README.md` (evaluation, tables, figures) and `docs/temporal_results.md` (development log, ablations, clip-length sweep).

## Reframing optimization

A downstream 9:16 auto-reframing correction uses 80% spatial and
20% temporal unit-mass-normalized saliency, linear centroid localization,
and scene-cut-aware EMA smoothing (alpha = 0.15). No model retraining
or checkpoint modification was required.

Evaluation: 47 additional DHF1K validation videos, 240 frames per video
(11,280 frames), excluding development videos 601, 603 and 608.

| Method | Fixation coverage | Crop jitter (px/frame) | Tracking error (px) |
| --- | ---: | ---: | ---: |
| Original spatial | 79.53% | 8.2515 | 47.00 |
| Original temporal | 82.05% | 1.9126 | 42.59 |
| Spatial + EMA | 81.64% | 1.1367 | 42.70 |
| 90:10 fusion + EMA | 81.81% | 1.0541 | 42.18 |
| 80:20 fusion + EMA | 81.96% | 0.9745 | 41.79 |
| Temporal + EMA | 81.44% | 0.5507 | 43.02 |

The selected fusion reduced mean crop jitter by 88.19% versus
the spatial baseline and 49.05% versus the original temporal method.
Mean fixation coverage decreased by 0.09 percentage points versus
the original temporal method.

Development video 601 improved from 0.83% to 82.50% fixation coverage.
This example was used for method selection, not independent validation.
The fusion is an application-level stability and localization trade-off,
not a universal improvement or an independent test-set result.

See [reframing results and methodology](docs/reframe_optimization/README.md)
and [corrected demonstrations](docs/reframe_optimization/demos/).

### Portable reframing reproduction

CUDA, CPU and MPS device selection is available through the portable
validation script.

Reproduce the 47-video experiment:

```bash
python scripts/validate_reframing_portable.py --device auto
```

Generate prediction caches for the development demonstrations:

```bash
python scripts/validate_reframing_portable.py --device auto --video-ids 601 603 608 --save-caches --out results/reframe_optimization/development
```

Render a corrected demonstration:

```bash
python scripts/render_corrected_demo_portable.py --video-id 601
```

Use fresh output and cache paths for repeat runs. The original archived
results and demonstration files are preserved.

Windows CUDA reproduction on development video 601 processed and
rendered all 240 frames successfully. Fixation coverage increased from
0.8310% to 83.3837%, compared with 82.5041% in the original MPS run.
This verifies reproducibility of the correction on one development
clip, not a repeat of the 47-video validation.

## Repository layout

| Folder | Contents |
| --- | --- |
| `models/` | Spatial model (`spatial_model.py`), temporal module (`convgru.py`, `temporal_spatial.py`) |
| `motion/`, `scene_detection/` | Farneback optical flow and warp; histogram scene-cut detector |
| `training/` | Spatial training, temporal stage-2 training (`train_stage2.py`), losses |
| `evaluation/` | Development evaluation scripts and the common evaluation framework (`evaluation/video/`) |
| `configs/` | Official evaluation configurations |
| `docs/` | Weights, ONNX models, results and reports (`spatial_v1`, `temporal_v1`, `temporal_v2`, `common_evaluation`) |
| `tests/`, `scripts/` | Tests and utility scripts |
| `person3/` | Boundary refinement network, DAVIS loader and CPU benchmark (see `person3/README.md`) |

## Quick start

Run the commands from the repository root using a Python environment with the required dependencies installed.

### Published model weights

Spatial model:

- `docs/spatial_v1/weights/spatial_model_v1.pth`

Temporal V2 checkpoints:

- `docs/temporal_v2/weights/temporal_spatial_v2_seed0.pth`
- `docs/temporal_v2/weights/temporal_spatial_v2_seed1.pth`
- `docs/temporal_v2/weights/temporal_spatial_v2_seed2.pth`

Load the published temporal V2 seed-0 model:

```python
import torch
from models.spatial_model import SpatialSaliencyModel
from models.temporal_spatial import TemporalSpatialModel

m = TemporalSpatialModel(
    SpatialSaliencyModel(pretrained=False),
    hid_ch=64
)

sd = torch.load(
    "docs/temporal_v2/weights/temporal_spatial_v2_seed0.pth",
    map_location="cpu"
)

m.load_state_dict(sd.get("model", sd), strict=True)
m.eval()
```

### Checkpoint compatibility verification

The published temporal V2 seed-0 checkpoint was successfully loaded using strict state-dictionary validation, with all parameter keys matching and a total of 1,310,193 model parameters.

Both `evaluation/demo_video.py` and `evaluation/reframe_demo.py` were successfully executed on the first 30 frames of DHF1K video 603 using this published checkpoint in an existing Windows Python environment.

These are checkpoint compatibility and execution smoke tests, not additional benchmark results or verification of a fresh-environment installation.

### Streaming ONNX model

The on-device model, `docs/temporal_v2/temporal_spatial_stream_v2.onnx`, takes one frame, its flow, a reset flag and the previous state, and returns the saliency map and the new state.

See [Temporal V2 documentation](docs/temporal_v2/README.md) for the exact interface.

### Official evaluation

Official evaluation requires the DHF1K dataset at `data/DHF1K/`.

On a fresh checkout, prepare the expected checkpoint directory using the three published temporal checkpoints:

```python
from pathlib import Path
import shutil

source = Path("docs/temporal_v2/weights")
target = Path("checkpoints/temporal_v2")
target.mkdir(parents=True, exist_ok=True)

for seed in range(3):
    name = f"temporal_spatial_v2_seed{seed}.pth"
    src = source / name
    dst = target / name

    if dst.exists():
        assert src.read_bytes() == dst.read_bytes(), f"Checkpoint differs: {dst}"
    else:
        shutil.copy2(src, dst)
```

Run the official evaluation after preparing the checkpoints:

```bash
python -m evaluation.video.cli --config configs/video_evaluation_official_v2_seed0.yaml --device auto --run-id official_v2_seed0
```

Extended evaluation (adds the fixation metrics NSS and fixation AUC, and TCC; seed 0):

```bash
python -m evaluation.video.cli --config configs/video_evaluation_official_v2_extended_seed0.yaml --device auto --run-id official_v2_extended_seed0
```

The TCC definition is in `docs/common_evaluation/TCC.md`. Our fixation ROC-AUC is not an exact reproduction of the official AUC-Judd.

### Original reframing demonstration

Legacy reframe demo (9:16 auto-crop driven by the saliency map):

```bash
python evaluation/reframe_demo.py --video data/DHF1K/video/603.AVI --ckpt docs/temporal_v2/weights/temporal_spatial_v2_seed0.pth --out results/reframe_demo.mp4
```

The legacy reframing script uses cubic-centroid localization and does not implement the corrected 80:20 fusion policy. Its EMA comparison is not scene-cut-aware.

For meaningful ground-truth tracking-error measurements, the corresponding DHF1K saliency annotations must also be available.

The script additionally generates `results/reframe_trajectory.png`. Preserve existing outputs before rerunning it.

For the corrected 80:20 fusion method, use the scripts described in Portable reframing reproduction.

## Status

| Component | Status |
| --- | --- |
| Spatial model (SALICON) | Done |
| Temporal module V2 (3 seeds), streaming ONNX | Done |
| Common evaluation framework and final results | Done |
| TCC implementation (motion-compensated and ground-truth TCC) | Done |
| Extended fixation and TCC evaluation | Done on videos 601-650, seed 0 (`docs/common_evaluation/extended_results/`): NSS +10.4%, fixation AUC +2.65%, TCC 0.982 to 0.997, shuffled AUC -8.0% |
| Earlier fixation subset (videos 601-620, seed 0) | Superseded by the 50-video run above; kept in `docs/common_evaluation/fixation_subset` |
| Boundary refinement | Trained and evaluated in a preliminary DAVIS pilot: boundary F-score 19.70% to 38.86%, IoU 18.37% to 36.00%. See `person3/README.md` |
| Published seed-0 checkpoint compatibility | Verified with strict state-dictionary loading |
| Original demonstration execution | Verified on 30 frames of DHF1K video 603 |
| Fresh-environment dependency installation | Not independently verified |
| TASED-Net comparison | Not completed |
| Android deployment and on-phone speed | Not completed. Laptop CPU benchmark only (`person3/README.md`) |

## Data and licences

DHF1K is not included (CC BY 4.0). Please cite: Wang et al., "Revisiting Video Saliency: A Large-scale Benchmark and a New Model", CVPR 2018, and Wang et al., "Revisiting Video Saliency Prediction in the Deep Learning Era", TPAMI 2019. TASED-Net code is not used or copied in this repository.

## Team

Abhinasree Goranta (spatial model, common evaluation, extended metrics and reframing optimization), Jada Naga Sai Praneeth (temporal consistency and motion), D S Sai Tejas Kumar (boundary refinement and CPU optimization).

## Clean CPU Environment Verification

Verified on Windows with Python 3.14.4 in a newly created virtual environment.

- PyTorch 2.11.0+cpu and torchvision 0.26.0+cpu.
- All dependencies in requirements.txt installed successfully.
- pip check reported no broken requirements.
- Published temporal checkpoint loaded successfully.
- PyTorch demonstration processed 10 DHF1K frames successfully.
- Integrated ONNX and trained boundary refinement pipeline processed 20 synthetic frames successfully.
- Both expected synthetic scene cuts were detected at frames 8 and 15.
- Both inference demonstrations were successfully repeated.

CPU installation commands:

    python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt
    python -m pip check

These are clean-environment smoke tests, not full benchmark reproductions.
CUDA, Android and other operating systems were not verified in this environment.

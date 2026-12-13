
# Spatial Saliency Model - Development Progress

**Developer:** Abhinasree Goranta  
**Role:** Person 1 - Spatial Saliency Model  
**Branch:** feature/spatial-model  
**Last updated:** December 13, 2026  
**Submission deadline:** January 1, 2027  

## 1. Objective

Develop a lightweight spatial saliency prediction model
using a pretrained MobileNetV3-Small backbone and a
lightweight decoder.

The spatial features and predicted saliency maps will
later be integrated with the temporal consistency and
boundary refinement modules.

## 2. Completed Work

- Project repository and directory setup
- Python virtual environment configuration
- PyTorch and Apple MPS GPU verification
- MobileNetV3-Small pretrained backbone verification
- SALICON dataset download and extraction
- Dataset archive integrity verification
- Image and annotation matching
- Exploratory data analysis
- Initial fixation annotation inspection
- Generation of eight EDA visualizations
- Preprocessing implementation and single-sample testing
- Initial PyTorch SALICON dataset class implementation

## 3. Dataset

SALICON 2017 is used for spatial model pretraining.

| Split | Images | Saliency Maps | Fixation Files |
|-------|--------|---------------|----------------|
| Train | 10000 | 10000 | 10000 |
| Validation | 5000 | 5000 | 5000 |
| Test | 5000 | 0 | 5000 |
| Total | 20000 | 15000 | 20000 |

The official test split does not provide public
ground-truth saliency maps. The inspected test MAT
file contains metadata but no gaze annotations.

The official dataset splits are preserved.

## 4. EDA Findings

- All 20000 images have a resolution of 640 x 480.
- 19999 images are RGB and one is grayscale.
- All 15000 available saliency maps are grayscale.
- All available image-map dimensions match.
- No duplicate image IDs were detected.
- No empty or constant saliency maps were detected.
- No image analysis errors were encountered.
- A pronounced centre bias was observed.
- Visual inspection showed plausible image-map alignment.

### Dataset Distribution

![Dataset Distribution](eda/01_dataset_distribution.png)

### Mean Saliency Intensity

![Mean Intensity](eda/03_mean_saliency_intensity.png)

### Saliency Standard Deviation

![Standard Deviation](eda/04_saliency_standard_deviation.png)

### Nonzero Pixel Ratio

![Nonzero Ratio](eda/05_nonzero_pixel_ratio.png)

### Average Training Saliency Map

![Centre Bias](eda/08_average_saliency_map.png)

## 5. Preprocessing Configuration

| Parameter | Value |
|-----------|-------|
| Original resolution | 480 x 640 |
| Input resolution | 192 x 256 |
| Image channels | 3 |
| Saliency channels | 1 |
| Image normalization | ImageNet |
| Saliency normalization | [0, 1] |
| Interpolation | Bilinear |
| Proposed batch size | 8 |
| Proposed random seed | 42 |
| Training device | Apple MPS |

All resolutions are expressed as height x width.

Preprocessing is performed dynamically to reduce
storage requirements.

## 6. Tensor Interface

Individual input image:

    [3, 192, 256]

Individual ground-truth saliency map:

    [1, 192, 256]

Expected batched input:

    [B, 3, 192, 256]

Expected batched saliency output:

    [B, 1, 192, 256]

The final spatial feature interface for temporal
integration will be confirmed after decoder implementation.

## 7. Backbone Verification

Backbone: MobileNetV3-Small

Pretrained weights: ImageNet

Backbone parameters: 927008

Verified test input:

    [1, 3, 224, 224]

Verified backbone feature output:

    [1, 576, 7, 7]

The initial backbone test successfully executed on MPS.

## 8. Reproduction Instructions

Clone the repository:

    git clone -b feature/spatial-model https://github.com/nagasaipraneethjada-collab/SIChackathon.git

Enter the project directory:

    cd SIChackathon

Create a virtual environment:

    python3 -m venv saliency-env

Activate on macOS or Linux:

    source saliency-env/bin/activate

Activate on Windows PowerShell:

    .\saliency-env\Scripts\Activate.ps1

Install dependencies:

    pip install -r requirements.txt

Download and extract SALICON into:

    data/raw/SALICON/

Expected directories:

    images/train/
    images/val/
    images/test/
    maps/train/
    maps/val/
    fixations/train/
    fixations/val/
    fixations/test/

Generate dataset metadata:

    python scripts/eda_salicon.py

Run statistical analysis:

    python scripts/analyze_salicon.py

Inspect fixation annotations:

    python scripts/analyze_fixations.py

Generate EDA visualizations:

    python scripts/visualize_salicon.py

Verify backbone:

    python scripts/test_backbone.py

## 9. Pending Work

- Complete SALICON dataset class verification
- Implement and verify DataLoader
- Validate fixation coordinate handling
- Implement lightweight spatial decoder
- Implement saliency loss functions
- Implement evaluation metrics
- Train spatial model on SALICON
- Evaluate against centre-bias baseline
- Export trained model
- Integrate with temporal consistency module
- Integrate with boundary refinement module

## 10. Repository Policy

Raw datasets, virtual environments, generated metadata,
large checkpoints and temporary files are excluded
from Git.

Dataset metadata must be generated locally before
using the SALICON dataset loader.

Dataset usage and redistribution must comply with
the applicable licensing terms.

## 11. Current Milestone

SALICON dataset preparation, initial EDA and
preprocessing implementation are complete.

Spatial model training has not started.

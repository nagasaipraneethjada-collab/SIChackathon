# Spatial Saliency Model V1

## Motion-Aware Temporal and Boundary-Consistent Video Saliency Detection for On-Device Applications

**Contributor:** Abhinasree Goranta (Person 1)\
**Module:** Spatial Saliency Detection\
**Branch:** `feature/spatial-model`\
**Status:** Trained, evaluated, benchmarked and exported.

## 1. Overview

The spatial saliency module predicts human visual attention regions from individual RGB images. It serves as the foundation for the proposed motion-aware video saliency detection system.

The model combines a pretrained MobileNetV3-Small encoder with a lightweight convolutional decoder to achieve a balance between saliency prediction quality and computational efficiency.

## 2. Objectives

- Develop a lightweight spatial saliency prediction architecture.
- Learn image-specific human attention patterns.
- Reduce dependence on generic centre-bias predictions.
- Maintain a compact model suitable for subsequent on-device deployment.
- Provide pretrained spatial features for temporal and boundary refinement modules.

## 3. Dataset

The spatial model was trained using the SALICON 2017 dataset.

| Split | Images | Purpose |
|---|---:|---|
| Training | 10,000 | Model optimization |
| Validation | 5,000 | Model selection and evaluation |
| Testing | 5,000 | Official test split |
| Total | 20,000 | Complete image collection |

The official dataset splits were preserved. Test annotations were unavailable locally; therefore, reported results are based on the validation set.

### Exploratory Data Analysis

- All 20,000 images were successfully inspected.
- Original image resolution: 640 × 480.
- All 15,000 annotated images were matched with their saliency maps and fixation files.
- No corrupted images or empty saliency maps were detected.
- A strong centre-bias pattern was observed in the average training saliency map.
- Fixation coordinate analysis confirmed one-based coordinate indexing.

## 4. Preprocessing

| Parameter | Configuration |
|---|---|
| Colour format | RGB |
| Input height | 192 |
| Input width | 256 |
| Resize interpolation | Bilinear |
| Antialiasing | Enabled |
| Image normalization | ImageNet normalization |
| Saliency map range | [0, 1] |
| Data augmentation | Disabled for V1 |

ImageNet normalization:

- Mean: `[0.485, 0.456, 0.406]`
- Standard deviation: `[0.229, 0.224, 0.225]`

The selected resolution preserves the original SALICON aspect ratio while reducing computational requirements.

## 5. Model Architecture

The spatial model consists of two components:

### Spatial Encoder

- MobileNetV3-Small.
- ImageNet pretrained initialization.
- Depthwise separable convolutional architecture.
- Output stride: 32.
- Output channels: 576.
- Parameters: 927,008.

### Lightweight Decoder

- Channel projection from 576 to 128 channels.
- Progressive bilinear upsampling.
- Depthwise separable convolution blocks.
- Batch normalization and ReLU activation.
- Single-channel prediction head.
- Sigmoid output activation.
- Parameters: 87,441.

### Tensor Flow

```text
RGB Input
[B, 3, 192, 256]
        |
MobileNetV3-Small Encoder
        |
[B, 576, 6, 8]
        |
Channel Projection
[B, 128, 6, 8]
        |
Decoder Block 1
[B, 64, 12, 16]
        |
Decoder Block 2
[B, 32, 24, 32]
        |
Decoder Block 3
[B, 16, 48, 64]
        |
Prediction Head
[B, 1, 48, 64]
        |
Bilinear Upsampling + Sigmoid
        |
Saliency Prediction
[B, 1, 192, 256]
```

**Total parameters: 1,014,449**

## 6. Loss Function

A combined saliency loss was used to optimize distribution similarity, spatial correlation and pixel-level prediction accuracy.

```text
Total Loss = KL Divergence + (1 - CC) + 0.5 × MSE
```

| Loss component | Weight |
|---|---:|
| KL Divergence | 1.0 |
| Correlation Loss | 1.0 |
| Mean Squared Error | 0.5 |

## 7. Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Hardware | Apple M3 |
| Accelerator | MPS |
| Precision | FP32 |
| Batch size | 8 |
| Optimizer | AdamW |
| Initial encoder learning rate | 0.00001 |
| Initial decoder learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Gradient clipping | 1.0 |
| Learning rate scheduler | ReduceLROnPlateau |
| Scheduler patience | 2 |
| Early stopping patience | 5 |
| Maximum configured epochs | 25 |
| Completed epochs | 20 |
| Best checkpoint epoch | 15 |
| Random seed | 42 |

Both the encoder and decoder were fine-tuned using differential learning rates.

Training was conducted through a smoke test, a three-epoch pilot run and subsequent full training resumed from the pilot checkpoint.

## 8. Training Results

| Epoch | Training Loss | Validation Loss | Validation CC |
|---|---:|---:|---:|
| 1 | 0.999384 | 0.604986 | 0.800117 |
| 3 | 0.543415 | 0.474933 | 0.832055 |
| 5 | 0.487906 | 0.450008 | 0.840735 |
| 10 | 0.436309 | 0.430372 | 0.848315 |
| 15 | 0.404845 | 0.423728 | 0.850932 |
| 20 | 0.379162 | 0.423789 | 0.850863 |

The best model was selected at epoch 15 using minimum validation loss.

Training loss continued to decrease after epoch 15, while validation performance largely plateaued, indicating diminishing generalization improvements.

![Training and validation loss](training/01_training_validation_loss.png)

![Training and validation CC](training/02_training_validation_cc.png)

![Generalization gap](training/07_generalization_gap.png)

Complete training records: [Training History](training/training_history.csv)

## 9. Evaluation Metrics

Seven evaluation metrics were implemented.

| Metric | Description | Preferred direction |
|---|---|---|
| CC | Correlation Coefficient | Higher |
| SIM | Similarity | Higher |
| KL | KL Divergence | Lower |
| MSE | Mean Squared Error | Lower |
| NSS | Normalized Scanpath Saliency | Higher |
| Fixation AUC | Fixation-based ROC-AUC | Higher |
| sAUC | Shuffled AUC | Higher |

Map-based metrics were evaluated at 192 × 256 resolution. Fixation-based metrics were evaluated at the original 480 × 640 resolution.

## 10. Baseline Comparison

Three reference baselines were evaluated:

1. Uniform saliency prediction.
2. Average training saliency map representing centre bias.
3. Untrained spatial decoder with an ImageNet-pretrained encoder.

All baselines and the trained model were evaluated on the same 5,000 validation images.

| Metric | Uniform | Centre Bias | Untrained | Trained |
|---|---:|---:|---:|---:|
| CC | 0.000000 | 0.557913 | -0.249939 | **0.850932** |
| SIM | 0.376023 | 0.551305 | 0.375988 | **0.750179** |
| KL | 1.197442 | 0.720958 | 1.197589 | **0.268788** |
| MSE | 0.187393 | 0.021863 | 0.149576 | **0.011744** |
| NSS | 0.000000 | 1.001833 | -0.479641 | **1.765434** |
| Fixation AUC | 0.500000 | 0.772478 | 0.373567 | **0.859321** |
| sAUC | 0.500000 | 0.506867 | 0.435415 | **0.728958** |

The trained model outperformed all three reference baselines across all seven metrics.

## 11. Relative Improvement over Centre Bias

| Metric | Relative improvement |
|---|---:|
| CC | 52.52% |
| SIM | 36.07% |
| KL reduction | 62.72% |
| MSE reduction | 46.29% |
| NSS | 76.22% |
| Fixation AUC | 11.24% |
| sAUC | 43.82% |

These results represent relative improvements in saliency evaluation metrics, not classification accuracy.

The improvement in shuffled AUC provides evidence that the model learns image-specific attention patterns beyond the generic centre-bias distribution.

## 12. Evaluation Variability

| Metric | Mean | Standard deviation |
|---|---:|---:|
| CC | 0.850932 | 0.071328 |
| SIM | 0.750179 | 0.067214 |
| KL | 0.268788 | 0.137788 |
| MSE | 0.011744 | 0.009926 |
| NSS | 1.765434 | 0.705701 |
| Fixation AUC | 0.859321 | 0.059274 |
| sAUC | 0.728958 | 0.102864 |

Standard deviations describe variation across individual validation images rather than variation across independent training runs.

Full evaluation records:

- [Per-image results](evaluation/trained_per_image_full.csv)
- [Mean metrics](evaluation/trained_summary_full.csv)
- [Standard deviations](evaluation/trained_std_full.csv)
- [Final baseline comparison](evaluation/final_model_comparison.csv)

## 13. Qualitative Evaluation

Twenty-four validation images were selected for qualitative evaluation.

| Group | Samples | Mean CC |
|---|---:|---:|
| Best | 6 | 0.980437 |
| Median | 6 | 0.864831 |
| Random | 6 | 0.877142 |
| Worst | 6 | 0.443424 |

Each visualization includes the original image, ground-truth saliency, model prediction, centre-bias baseline, prediction overlay and absolute error map.

### Best Predictions

![Best predictions](qualitative/best_predictions.jpg)

### Median Predictions

![Median predictions](qualitative/median_predictions.jpg)

### Random Predictions

![Random predictions](qualitative/random_predictions.jpg)

### Worst Predictions

![Worst predictions](qualitative/worst_predictions.jpg)

### Observed Strengths

- Localization of prominent human subjects.
- Identification of faces and dominant objects.
- Detection of off-centre salient regions.
- Prediction of multiple attention regions.

### Observed Limitations

- Reduced precision for small salient objects.
- Difficulty with certain text-heavy scenes.
- Missed secondary attention regions.
- Overly smooth predictions in complex scenes.

The reduced input resolution and low-resolution encoder feature representation are possible contributing factors. Further controlled experiments are required to establish their individual effects.

## 14. Computational Efficiency

### Model Size

| Parameter | Result |
|---|---:|
| Encoder parameters | 927,008 |
| Decoder parameters | 87,441 |
| Total parameters | 1,014,449 |
| Raw FP32 parameter size | 3.8698 MiB |
| Training checkpoint size | 11.9041 MiB |
| Exported complete model | 4.1997 MB |

![Parameter distribution](benchmark/01_parameter_distribution.png)

![Model size comparison](benchmark/02_model_size_comparison.png)

### Inference Benchmark

Benchmark configuration:

- Apple M3 MacBook Air.
- FP32 precision.
- Four CPU threads.
- 30 warm-up iterations.
- 100 measured iterations per configuration.
- Fixed validation image.
- Explicit MPS synchronization.

| Configuration | CPU latency | MPS latency |
|---|---:|---:|
| Batch 1 | 42.7671 ms | 8.0116 ms |
| Batch 4 | 87.9876 ms | 10.3835 ms |
| Batch 8 | 102.7663 ms | 13.3156 ms |
| Preprocessing-inclusive | 43.0593 ms | 10.4112 ms |

![Inference latency](benchmark/03_inference_latency.png)

### Inference Throughput

| Batch size | CPU images/sec | MPS images/sec |
|---|---:|---:|
| 1 | 23.38 | 124.82 |
| 4 | 45.46 | 385.23 |
| 8 | 77.85 | 600.80 |

Preprocessing-inclusive single-image throughput:

- CPU: 23.22 images/sec.
- MPS: 96.05 images/sec.

![Inference throughput](benchmark/04_inference_throughput.png)

![Single-frame latency](benchmark/05_single_frame_latency.png)

Batch throughput must not be interpreted as sequential video processing FPS.

## 15. Project Target Assessment

| Target | Spatial model result | Status |
|---|---|---|
| Model size ≤ 16 MB | 4.1997 MB | Met |
| MPS latency ≤ 40 ms | 10.4112 ms | Met |
| MPS throughput ≥ 25 FPS | 96.05 images/sec | Met |
| CPU latency ≤ 40 ms | 43.0593 ms | Not met |
| Integrated video latency | Pending | Not evaluated |
| Android deployment | Pending | Not evaluated |

These results characterize only the spatial module on desktop hardware.

## 16. Exported Model Weights

The best checkpoint from epoch 15 was exported into three CPU-compatible PyTorch state dictionaries.

| File | Size |
|---|---:|
| `weights/spatial_model_v1.pth` | 4.1997 MB |
| `weights/spatial_encoder_v1.pth` | 3.8308 MB |
| `weights/spatial_decoder_v1.pth` | 0.3677 MB |

The complete model and separately loaded encoder and decoder were verified using eight validation images.

Maximum prediction difference: **0.0**

Model metadata and SHA-256 checksums are available in [model_metadata.json](weights/model_metadata.json).

## 17. Integration Interface

```text
Input:          [B, 3, 192, 256]
Encoder output: [B, 576, 6, 8]
Decoder output: [B, 1, 192, 256]
Output range:   [0, 1]
```

The exported encoder and decoder provide pretrained spatial components for subsequent motion-aware temporal refinement and boundary refinement.

The temporal module must preserve or restore compatibility with the decoder input interface. Channel compression should be considered to control temporal module parameter count.

## 18. Repository Structure

```text
docs/spatial_v1/
├── README.md
├── training/
├── evaluation/
├── qualitative/
├── benchmark/
└── weights/
```

Relevant source files:

```text
models/spatial.py
models/decoder.py
models/spatial_model.py
datasets/salicon.py
datasets/dataloader.py
utils/preprocessing.py
utils/fixations.py
training/losses.py
training/train_spatial.py
training/training_utils.py
evaluation/saliency_metrics.py
evaluation/fixation_metrics.py
evaluation/shuffled_auc.py
evaluation/efficient_fixation_pool.py
configs/spatial.yaml
scripts/evaluate_baselines.py
scripts/evaluate_trained_model.py
scripts/visualize_predictions.py
scripts/benchmark_spatial.py
scripts/export_spatial_weights.py
```

## 19. Research Limitations

- Results are based on the SALICON validation set rather than an independent test set.
- Only one training seed has been evaluated.
- Reference baselines are not equivalent to state-of-the-art external model comparisons.
- Fixation ROC-AUC and shuffled AUC implementations may differ from official benchmark protocols.
- Spatial predictions do not incorporate temporal information.
- Boundary consistency has not yet been evaluated.
- Desktop benchmarks do not establish sustained Android performance.
- Video decoding, optical flow, temporal refinement and boundary refinement are excluded from spatial inference measurements.

## 20. Conclusion

The spatial saliency model achieves a validation CC of 0.850932 and shuffled AUC of 0.728958 using approximately 1.014 million parameters and 4.20 MB of exported FP32 weights.

The results demonstrate improved saliency prediction over uniform, centre-bias and untrained reference baselines while maintaining a compact architecture.

The trained spatial model provides a verified foundation for subsequent temporal integration, boundary refinement and on-device deployment experiments.

import sys
import time
import io
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.spatial_model import SpatialSaliencyModel
from utils.preprocessing import preprocess_image


# -------------------------------------------------
# Configuration
# -------------------------------------------------

SEED = 42

HEIGHT = 192
WIDTH = 256

BATCH_SIZES = [1, 4, 8]

WARMUP = 30
ITERATIONS = 100

CHECKPOINT_PATH = (
    ROOT / "checkpoints/spatial_v1/full/best.pth"
)

METADATA_PATH = (
    ROOT / "results/eda_salicon/salicon_metadata.csv"
)

OUTPUT_DIR = (
    ROOT / "results/spatial_v1/full/benchmark"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------
# Device synchronization
# -------------------------------------------------

def synchronize(device):

    if device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cuda":
        torch.cuda.synchronize()


# -------------------------------------------------
# Load trained model
# -------------------------------------------------

def load_model(device):

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    model = SpatialSaliencyModel(
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)
    model.eval()

    assert checkpoint["epoch"] == 15

    return model


# -------------------------------------------------
# Model size analysis
# -------------------------------------------------

def analyze_model_size(model):

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    encoder_parameters = sum(
        p.numel() for p in model.encoder.parameters()
    )

    decoder_parameters = sum(
        p.numel() for p in model.decoder.parameters()
    )

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    buffer_bytes = sum(
        b.numel() * b.element_size()
        for b in model.buffers()
    )

    # Measure serialized inference-only state_dict
    # without creating a permanent weights file.

    buffer = io.BytesIO()

    torch.save(
        model.state_dict(),
        buffer
    )

    weights_bytes = buffer.getbuffer().nbytes

    buffer.close()

    results = {
        "total_parameters": total_parameters,
        "encoder_parameters": encoder_parameters,
        "decoder_parameters": decoder_parameters,
        "parameter_size_mib": (
            parameter_bytes / 1024**2
        ),
        "buffer_size_mib": (
            buffer_bytes / 1024**2
        ),
        "weights_size_mib": (
            weights_bytes / 1024**2
        ),
        "weights_size_mb": (
            weights_bytes / 1e6
        ),
        "checkpoint_size_mib": (
            CHECKPOINT_PATH.stat().st_size / 1024**2
        )
    }

    return results


# -------------------------------------------------
# Calculate latency statistics
# -------------------------------------------------

def summarize_latency(
    timings,
    device,
    batch_size,
    benchmark_type
):

    timings = np.asarray(
        timings,
        dtype=np.float64
    )

    mean_ms = timings.mean()

    assert np.isfinite(timings).all()
    assert (timings > 0).all()

    return {
        "device": str(device),
        "benchmark": benchmark_type,
        "batch_size": batch_size,
        "iterations": len(timings),
        "mean_latency_ms": mean_ms,
        "median_latency_ms": np.median(timings),
        "std_latency_ms": timings.std(),
        "min_latency_ms": timings.min(),
        "max_latency_ms": timings.max(),
        "p95_latency_ms": np.percentile(
            timings, 95
        ),
        "p99_latency_ms": np.percentile(
            timings, 99
        ),
        "throughput_images_per_sec": (
            batch_size * 1000 / mean_ms
        )
    }


# -------------------------------------------------
# Model-only inference benchmark
# -------------------------------------------------

@torch.inference_mode()
def benchmark_model(
    model,
    input_tensor,
    device,
    batch_size
):

    inputs = input_tensor.repeat(
        batch_size, 1, 1, 1
    ).to(device)

    assert inputs.shape == (
        batch_size, 3, HEIGHT, WIDTH
    )

    # Warm-up

    for _ in range(WARMUP):
        output = model(inputs)

    synchronize(device)

    assert output.shape == (
        batch_size, 1, HEIGHT, WIDTH
    )

    assert torch.isfinite(output).all().item()

    timings = []

    for _ in tqdm(
        range(ITERATIONS),
        desc=f"{device} | Batch {batch_size}"
    ):

        synchronize(device)

        start = time.perf_counter()

        output = model(inputs)

        synchronize(device)

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        timings.append(elapsed_ms)

    return summarize_latency(
        timings,
        device,
        batch_size,
        "model_only"
    )


# -------------------------------------------------
# Preprocessing-inclusive benchmark
# -------------------------------------------------

@torch.inference_mode()
def benchmark_pipeline(model, image, device):

    def run_pipeline():

        tensor = preprocess_image(image)

        tensor = tensor.unsqueeze(0).to(device)

        prediction = model(tensor)

        # Transfer prediction back to CPU.

        prediction = prediction.cpu()

        synchronize(device)

        return prediction

    for _ in range(WARMUP):
        run_pipeline()

    timings = []

    for _ in tqdm(
        range(ITERATIONS),
        desc=f"{device} | Image pipeline"
    ):

        synchronize(device)

        start = time.perf_counter()

        prediction = run_pipeline()

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        timings.append(elapsed_ms)

    assert prediction.shape == (
        1, 1, HEIGHT, WIDTH
    )

    assert torch.isfinite(prediction).all().item()

    return summarize_latency(
        timings,
        device,
        1,
        "preprocessing_inclusive"
    )


# -------------------------------------------------
# Main
# -------------------------------------------------

def main():

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("=" * 65)
    print("SPATIAL MODEL INFERENCE BENCHMARK")
    print("=" * 65)

    print("Platform:", platform.platform())
    print("Architecture:", platform.machine())
    print("PyTorch:", torch.__version__)
    print("CPU threads:", torch.get_num_threads())
    print("MPS available:",
          torch.backends.mps.is_available())

    print("Input resolution:", HEIGHT, "x", WIDTH)
    print("Precision: FP32")
    print("Warm-up iterations:", WARMUP)
    print("Measured iterations:", ITERATIONS)
    print("Checkpoint epoch: 15")

    # Load a reproducibly selected validation image.

    metadata = pd.read_csv(METADATA_PATH)

    validation = metadata.loc[
        metadata["split"] == "val"
    ]

    sample = validation.sample(
        n=1,
        random_state=SEED
    ).iloc[0]

    with Image.open(
        ROOT / sample["image_path"]
    ) as img:

        image = img.convert("RGB")

    print("Benchmark image:", sample["image_id"])

    input_tensor = preprocess_image(
        image
    ).unsqueeze(0)

    # Model size analysis

    cpu_model = load_model(
        torch.device("cpu")
    )

    size_results = analyze_model_size(cpu_model)

    print("\n" + "=" * 65)
    print("MODEL SIZE ANALYSIS")
    print("=" * 65)

    for key, value in size_results.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")

        else:
            print(f"{key}: {value}")

    pd.DataFrame(
        [size_results]
    ).to_csv(
        OUTPUT_DIR / "model_size.csv",
        index=False
    )

    del cpu_model

    # Available devices

    devices = [torch.device("cpu")]

    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    records = []

    for device in devices:

        print("\n" + "=" * 65)
        print("BENCHMARKING DEVICE:", device)
        print("=" * 65)

        model = load_model(device)

        for batch_size in BATCH_SIZES:

            result = benchmark_model(
                model,
                input_tensor,
                device,
                batch_size
            )

            records.append(result)

            print(
                f"Batch {batch_size}: "
                f"{result['mean_latency_ms']:.3f} ms | "
                f"{result['throughput_images_per_sec']:.2f} "
                "images/sec"
            )

        pipeline_result = benchmark_pipeline(
            model,
            image,
            device
        )

        records.append(pipeline_result)

        del model

        if device.type == "mps":
            torch.mps.empty_cache()

    results = pd.DataFrame(records)

    assert len(results) == len(devices) * 4

    results.to_csv(
        OUTPUT_DIR / "inference_benchmark.csv",
        index=False
    )

    display_columns = [
        "device",
        "benchmark",
        "batch_size",
        "mean_latency_ms",
        "median_latency_ms",
        "p95_latency_ms",
        "throughput_images_per_sec"
    ]

    print("\n" + "=" * 65)
    print("FINAL BENCHMARK RESULTS")
    print("=" * 65)

    print(
        results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nOutput directory:", OUTPUT_DIR)

    print("\nALL BENCHMARK CHECKS PASSED")


if __name__ == "__main__":
    main()

from pathlib import Path
import onnxruntime as ort

# Path to teammates' trained model
MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "temporal_v2"
    / "temporal_spatial_stream_v2.onnx"
)

print("\nTeam ONNX Model Inspection")
print("-" * 45)

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

print("Model found:", MODEL_PATH)

print(
    "Model file size:",
    round(MODEL_PATH.stat().st_size / (1024 ** 2), 2),
    "MB"
)

# Load model using CPU
session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

print("\nModel loaded successfully!")
print("Providers:", session.get_providers())

# Inspect model inputs
print("\nMODEL INPUTS")
print("-" * 45)

for i, item in enumerate(session.get_inputs()):

    print(f"\nInput {i + 1}")
    print("Name:", item.name)
    print("Shape:", item.shape)
    print("Type:", item.type)

# Inspect model outputs
print("\nMODEL OUTPUTS")
print("-" * 45)

for i, item in enumerate(session.get_outputs()):

    print(f"\nOutput {i + 1}")
    print("Name:", item.name)
    print("Shape:", item.shape)
    print("Type:", item.type)

print("\nTeam model inspection successful!")
 

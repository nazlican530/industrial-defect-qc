import torch
import numpy as np
import pandas as pd
import platform
import json
import sys
from torchvision import models
import torchvision
from pathlib import Path
from time import perf_counter

OUT = Path("outputs/results/neu_det_cpu_gpu_q1")
OUT.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
torch.set_num_threads(4)

WARMUP = 10
RUNS = 100

def create_model(name):
    if name == "MobileNetV3-Large":
        m = models.mobilenet_v3_large(weights=None)
        m.classifier[3] = torch.nn.Linear(
            m.classifier[3].in_features, 6
        )
    elif name == "DenseNet121":
        m = models.densenet121(weights=None)
        m.classifier = torch.nn.Linear(
            m.classifier.in_features, 6
        )
    elif name == "ResNet50":
        m = models.resnet50(weights=None)
        m.fc = torch.nn.Linear(
            m.fc.in_features, 6
        )
    elif name == "EfficientNet-B0":
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = torch.nn.Linear(
            m.classifier[1].in_features, 6
        )
    return m.eval()

names = [
    "MobileNetV3-Large",
    "DenseNet121",
    "ResNet50",
    "EfficientNet-B0"
]

assert torch.backends.mps.is_available()

devices = ["cpu", "mps"]
base_input = torch.randn(1, 3, 224, 224)
rows = []
raw = []

def sync(device):
    if device == "mps":
        torch.mps.synchronize()

for name in names:
    model = create_model(name)

    for device in devices:
        model = model.to(device)
        x = base_input.to(device)

        print("\nMODEL:", name,
              "| DEVICE:", device, flush=True)

        times = []

        with torch.inference_mode():
            for _ in range(WARMUP):
                model(x)

            sync(device)

            for _ in range(RUNS):
                sync(device)
                start = perf_counter()

                model(x)

                sync(device)
                elapsed = (perf_counter()-start)*1000
                times.append(elapsed)

        times = np.array(times)

        for i, value in enumerate(times):
            raw.append({
                "model": name,
                "device": device,
                "iteration": i + 1,
                "latency_ms": value
            })

        result = {
            "model": name,
            "device": device,
            "mean_ms": float(times.mean()),
            "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "std_ms": float(times.std(ddof=1)),
            "fps": float(1000 / times.mean()),
            "parameters": sum(
                p.numel() for p in model.parameters()
            )
        }

        rows.append(result)
        print(result, flush=True)

        model.to("cpu")
        del x

        if device == "mps":
            torch.mps.empty_cache()

df = pd.DataFrame(rows)

df.to_csv(OUT / "benchmark.csv", index=False)
pd.DataFrame(raw).to_csv(
    OUT / "raw_measurements.csv", index=False
)

metadata = {
    "platform": platform.platform(),
    "python": sys.version,
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "cpu_threads": torch.get_num_threads(),
    "batch_size": 1,
    "input_size": [224, 224],
    "classes": 6,
    "warmup": WARMUP,
    "repetitions": RUNS,
    "precision": "float32",
    "weights": "untrained",
    "input_type": "synthetic",
    "includes_device_transfer": False,
    "includes_preprocessing": False,
    "training": False
}

(OUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n=== FINAL RESULTS ===")
print(df.round(4).to_string(index=False))
print("\nBENCHMARK COMPLETED")
print("TOTAL MEASUREMENTS:", len(raw))
print("RESULTS:", OUT)

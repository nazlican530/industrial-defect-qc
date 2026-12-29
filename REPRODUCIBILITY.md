# NEU-DET Reproducibility Guide

## 1. Repository Setup

    git clone https://github.com/nazlican530/industrial-defect-qc.git
    cd industrial-defect-qc

## 2. Python Environment

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

A dependency lock file is also provided:

    requirements-lock.txt

Platform-specific dependency adjustments may be required.

## 3. Dataset

The original NEU-DET dataset must be obtained separately.

The final experimental partition contains 1,799 images:

- Training: 1,259
- Validation: 270
- Test: 270

The archived split manifest is available at:

    reproducibility/dataset_splits/split_manifest.csv

The original scripts expect the dataset under:

    data/NEU-DET/split_1799/

## 4. Original Experimental Records

Original manuscript records are preserved in:

    reproducibility/results/original_paper/

These include:

- Four-model classification comparison
- Bootstrap confidence intervals
- Calibration metrics
- McNemar test results
- Confidence and margin analysis
- Training logs

The original MobileNetV3-Large evaluation achieved
268 correct predictions out of 270 test images.

The original decision policy routed 237 images to
human review, leaving 33 eligible samples.

## 5. Retrained MobileNetV3-Large Checkpoint

A separate model was trained on 28 December 2026.

The expected checkpoint location is:

    outputs/models/best_model_mobilenetv3.pt

Retrained experimental records are stored in:

    reproducibility/results/retrained_20261228/

The retrained checkpoint achieved the same aggregate
accuracy of 99.26%, but individual predictions and
review coverage differ from the original experiment.

The retrained model produced 234 human-review cases
and 36 eligible samples.

It must not be treated as the original manuscript checkpoint.

## 6. Confidence Analysis

After preparing the dataset and retrained checkpoint,
the confidence analysis implementation can be executed:

    python -m src.confidence_analysis

This script writes evaluation outputs under outputs/.

The archived original manuscript records remain separate.

## 7. Robustness Evaluation

    python -m src.stress_test

The original implementation evaluates degradation
intensities of 0.0, 0.3, 0.6 and 0.9.

Random seeds are not explicitly fixed by the original
script. Exact stochastic reproduction is not guaranteed.

Running this script with the retrained checkpoint
constitutes a separate evaluation.

## 8. CPU/MPS Benchmark

    python reproducibility/scripts/benchmark_neudet_cpu_gpu_q1.py

The archived benchmark uses synthetic inputs, untrained
model weights, batch size 1, 10 warm-up iterations and
100 measured iterations.

Apple MPS availability is required by this script.

Original benchmark records are stored in:

    reproducibility/benchmarks/neu_det_cpu_gpu_q1/

The measured values represent architecture forward-pass
latency rather than end-to-end application latency.

## 9. Reproducibility Limitations

Original manuscript evaluation records have been preserved.

The original final checkpoints have not all been recovered.

Historical EfficientNet-B0 and ResNet50 checkpoints have
not been conclusively linked to the final manuscript results.

The original DenseNet121 and MobileNetV3-Large checkpoints
remain unavailable in the inspected local archives.

A complete clean-environment reproduction of the original
experiments has not yet been established.

The retrained model is provided separately to support
prototype execution, not exact historical reproduction.

All inspection decisions remain under human supervision.

## 10. Retrained Model Release

Release tag: v1.0-neudet-retrained

https://github.com/nazlican530/industrial-defect-qc/releases

Archive: RobustDefect_NEUDET_Retrained_20261228.zip

Verify the downloaded archive using the SHA-256 value in
reproducibility/SHA256SUMS.txt.

Extract the archive into the repository root while
preserving the original directory structure.

This checkpoint is provided for prototype execution
and is not the original manuscript checkpoint.

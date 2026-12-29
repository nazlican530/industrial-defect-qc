# RobustDefect-LLM — NEU-DET

Explainable and robustness-aware industrial surface defect
classification with confidence-aware decision support and
LLM-assisted reporting.

This repository contains the NEU-DET classification backend
of the RobustDefect-LLM research framework.

## Research Repositories

- Main project:
  https://github.com/nazlican530/RobustDefect-LLM
- Severstal inspection backend:
  https://github.com/nazlican530/industrial-defect-qc-severstal
- NEU-DET mobile application:
  https://github.com/nazlican530/mobile-app
- Severstal mobile application:
  https://github.com/nazlican530/mobile-app-severstal

## Dataset

NEU-DET contains six steel surface defect categories:

- Crazing
- Inclusion
- Patches
- Pitted surface
- Rolled-in scale
- Scratches

The final experimental partition contains 1,799 images:

| Partition | Images |
|---|---:|
| Training | 1,259 |
| Validation | 270 |
| Test | 270 |

The original split manifest is provided under
`reproducibility/dataset_splits/`.

## Original Classification Results

Results recorded for the original 270-image test partition:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| EfficientNet-B0 | 0.951852 | 0.951554 |
| ResNet50 | 0.796296 | 0.732392 |
| DenseNet121 | 0.988889 | 0.988885 |
| MobileNetV3-Large | 0.992593 | 0.992592 |

MobileNetV3-Large correctly classified 268 of 270 images.

The original evaluation records, calibration metrics,
bootstrap confidence intervals and statistical comparison
results are available in:

`reproducibility/results/original_paper/`

## Confidence-Aware Decision Support

The decision policy uses:

- Confidence threshold: 0.90
- Top-2 probability margin threshold: 0.10

Samples below either threshold are routed to HUMAN REVIEW.

Original experimental results:

| Metric | Value |
|---|---:|
| Test images | 270 |
| Human review | 237 |
| Eligible samples | 33 |
| Eligible coverage | 12.22% |
| Observed eligible errors | 0 |

These findings do not establish zero operational risk.

NEU-DET contains defect categories only and does not provide
a defect-free class. Eligibility must not be interpreted as
automatic acceptance of a manufactured product.

Final decisions remain under human supervision.

## Retrained MobileNetV3-Large Model

A separate MobileNetV3-Large model was trained on
28 December 2026.

Its recorded test results were:

| Metric | Value |
|---|---:|
| Correct predictions | 268/270 |
| Accuracy | 99.26% |
| Human review | 234 |
| Eligible samples | 36 |
| Eligible coverage | 13.33% |
| Observed eligible errors | 0 |

The retrained model is not identical to the original
manuscript checkpoint.

Although its aggregate accuracy is identical, its individual
predictions and review coverage differ.

The two experimental records are intentionally kept separate.

Retrained results are available in:

`reproducibility/results/retrained_20261228/`

## Robustness Evaluation

The implementation in `src/stress_test.py` evaluates
four degradation intensities:

0.0, 0.3, 0.6 and 0.9.

Degradations include Gaussian blur, brightness changes and
additive Gaussian noise, with independent application
probabilities of 0.70.

The original implementation does not explicitly fix random
seeds or automatically export structured evaluation results.

## Computational Benchmark

The archived CPU/MPS architecture benchmark uses:

- Batch size: 1
- Input resolution: 224 x 224
- Float32 precision
- 10 warm-up iterations
- 100 measured iterations
- Synthetic input tensors
- Untrained model weights
- PyTorch 2.8.0
- torchvision 0.23.0

The benchmark measures model forward-pass latency rather
than end-to-end application latency.

| Model | CPU (ms) | MPS (ms) |
|---|---:|---:|
| MobileNetV3-Large | 41.9014 | 3.9638 |
| DenseNet121 | 16.6077 | 11.2439 |
| ResNet50 | 12.8804 | 6.3004 |
| EfficientNet-B0 | 89.6085 | 5.0341 |

This archived 100-iteration benchmark is documented as a
separate measurement run.

Raw measurements and environment metadata are available in:

`reproducibility/benchmarks/neu_det_cpu_gpu_q1/`

## Explainable AI and LLM Reporting

The framework incorporates Grad-CAM-based visual explanations
and structured LLM-assisted reporting.

The language model does not determine the defect class or
override the decision policy.

## Installation

Create an isolated Python environment and install the
repository dependencies:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

Additional configuration and model checkpoints are required
before running the backend.

Never commit API keys, database credentials or private
environment configuration files.

## Reproducibility Status

Original evaluation records have been preserved.

Five copies of the original detailed confidence analysis
were verified to have identical SHA-256 hashes.

The original final checkpoints have not all been recovered.
Recovered historical EfficientNet-B0 and ResNet50 checkpoints
have not been conclusively linked to the manuscript results.

The original DenseNet121 and MobileNetV3-Large checkpoints
remain unavailable in the inspected local archives.

The retrained MobileNetV3-Large checkpoint must not be
represented as the original experimental checkpoint.

Complete clean-environment reproduction of all original
experiments has not yet been established.

## Authors

- Nazlıcan Yurtseven
  ORCID: https://orcid.org/0009-0004-6462-1612
- Halûk Gümüşkaya

## Related Preprint

https://doi.org/10.48550/arXiv.2608.08589

## License

See the LICENSE file for the repository software license.
Dataset and checkpoint distribution conditions must be
considered separately.

# Sparse RVT-T

## Activity-Driven Sparse Recurrent Vision Transformer for Efficient Event-Based Object Detection

**Sparse RVT-T** is a research extension of **RVT-Tiny (RVT-T)** for efficient event-based object detection on resource-constrained edge hardware.

The project introduces **activity-driven dynamic token sparsity** into the attention stages of RVT-T. Tokens are ranked according to event-driven feature activity, and only the most active tokens are processed by the sparse attention path.

The objective is to reduce attention computation and end-to-end inference latency while preserving detection accuracy.

> **Important:** This repository is a research extension of RVT and is not the official RVT implementation. The original RVT architecture was introduced by Gehrig and Scaramuzza at CVPR 2023.

---

## Research Motivation

Event cameras generate asynchronous events rather than conventional image frames. Their sparse temporal output makes them attractive for low-latency and energy-efficient edge vision.

However, transformer-based event-vision models can still perform substantial computation because attention layers process large spatial feature maps even when activity is unevenly distributed.

Sparse RVT-T investigates a simple question:

> **Can activity-driven dynamic sparsity reduce the computational cost of RVT-T while preserving event-based object-detection accuracy on resource-constrained edge hardware?**

The approach dynamically selects the most active spatial tokens before attention computation.

---

## Method Overview

The Sparse RVT-T processing pipeline is:

```text
Event Representation
        │
        ▼
RVT-T Feature Extraction
        │
        ▼
Activity Scoring
        │
        ▼
Global Top-K Token Selection
        │
        ▼
Sparse Window/Grid Attention
        │
        ▼
Recurrent RVT-T Pipeline
        │
        ▼
FPN + YOLOX Detection Head
```

For a selected RVT-T stage:

1. Spatial activity is estimated from the feature representation.
2. Tokens are ranked according to their activity scores.
3. Global Top-K selection determines the active-token mask.
4. Selected tokens are gathered into the sparse attention path.
5. Window/Grid attention operates on the selected representation.
6. Sparse outputs are scattered back to their corresponding spatial positions.
7. The remaining RVT-T pipeline continues normally.

The sparsification mechanism is configurable independently across RVT-T stages.

---

## Sparse Attention Implementation

RVT uses structured **Window Attention** and **Grid Attention**.

Global activity-driven Top-K selection therefore produces different numbers of active tokens inside individual attention partitions.

Sparse RVT-T handles this by:

1. partitioning the feature map using the original RVT Window/Grid structure;
2. determining active tokens within each partition;
3. packing active tokens into a batched representation;
4. padding partitions to the maximum active-token count, `Kmax`;
5. masking padded positions during sparse attention;
6. scattering valid outputs back to their original token positions.

Consequently, practical sparse-attention execution includes packing and padding overhead and is closer to computation over a batched `Kmax` representation than an idealized sum of independent partition sizes.

The current implementation sparsifies the **self-attention computation**.

Other components remain dense, including:

- convolution/downsampling operations;
- MLP blocks;
- recurrent units;
- feature pyramid network;
- YOLOX detection head.

Therefore, attention-level acceleration does not translate directly into the same whole-model speed-up.

---

## RVT-T Stage Structure

For the GEN1 configuration used in this work, the RVT-T backbone contains four stages:

| Stage | Spatial Resolution | Embedding Dimension | Spatial Tokens |
|---|---:|---:|---:|
| S1 | 64 × 80 | 32 | 5120 |
| S2 | 32 × 40 | 64 | 1280 |
| S3 | 16 × 20 | 128 | 320 |
| S4 | 8 × 10 | 256 | 80 |

At **50% sparsity**, the corresponding numbers of active attention tokens are:

| Stage | Dense Tokens | Active Tokens |
|---|---:|---:|
| S1 | 5120 | 2560 |
| S2 | 1280 | 640 |
| S3 | 320 | 160 |
| S4 | 80 | 40 |

The spatial feature-map dimensions themselves remain unchanged.

---

## Configuration

Activity-driven sparsity is controlled through the model configuration.

Example:

```yaml
activity_sparsity:
  enable: true
  retention: 0.5
  selection: activity
  stages: [1]
```

### Parameters

`enable`

Enables or disables the sparse attention path.

`retention`

Fraction of spatial tokens retained for attention computation.

`selection`

Supported selection strategies:

```text
activity
random
```

`activity` selects tokens using feature activity.

`random` provides a random-selection baseline for comparison.

`stages`

Specifies the RVT-T stages where activity-driven sparsity is enabled.

Examples:

```yaml
stages: [1]
```

```yaml
stages: [1, 2]
```

```yaml
stages: [1, 2, 3]
```

```yaml
stages: [1, 2, 3, 4]
```

---

## Sparsity Convention

Experimental results are reported using **Sparsity (%)** only.

- **0% sparsity** represents dense RVT-T.
- **25%, 50%, and 75% sparsity** are the evaluated sparse operating points.
- Higher sparsity means a larger fraction of attention tokens is skipped.

The implementation internally uses the `retention` configuration parameter, but all experimental tables, figures, and discussion report **Sparsity (%)**.

---

## GEN1 Detection Results

Experiments were performed on the **Prophesee GEN1 Automotive Detection Dataset** using RVT-T.

### Dense RVT-T Baseline

| Metric | Result |
|---|---:|
| mAP | 45.755 |
| AP50 | 71.064 |
| AP75 | 48.787 |
| AP Large | 55.010 |
| AP Medium | 52.213 |
| AP Small | 38.364 |

---

## S1 Sparsity Sweep

Activity-driven sparsity was first evaluated on Stage 1.

| S1 Sparsity | mAP | ΔmAP vs. Dense |
|---:|---:|---:|
| 0% | 45.755 | — |
| 25% | 45.694 | -0.061 |
| 50% | 45.623 | -0.132 |
| 75% | 45.528 | -0.227 |

The results show that substantial S1 attention sparsity can be introduced with relatively small degradation in GEN1 detection accuracy.

---

## Stage Sensitivity at 50% Sparsity

Each RVT-T stage was also evaluated individually at 50% sparsity.

| Sparse Stage | mAP | ΔmAP | Pi 5 Attention Speed-up |
|---|---:|---:|---:|
| S1 | 45.623 | -0.132 | 2.220× |
| S2 | 45.671 | -0.084 | 2.004× |
| S3 | 45.270 | -0.485 | 1.896× |
| S4 | 45.511 | -0.245 | 2.162× |

Among the individual-stage experiments, **S2 showed the smallest accuracy degradation**, while **S3 was the most accuracy-sensitive** at 50% sparsity.

The measured sparse attention path achieved approximately **2× attention-level speed-up** across the four stages on Raspberry Pi 5.

---

## Raspberry Pi 5 End-to-End Benchmark

The final edge-device experiments progressively enabled 50% sparsity across RVT-T stages.

| Sparse Stages | Latency (ms) | Speed-up | mAP | ΔmAP |
|---|---:|---:|---:|---:|
| Dense | 719.885 | 1.000× | 45.755 | — |
| S1 | 682.472 | 1.055× | 45.623 | -0.132 |
| S1 + S2 | 655.280 | 1.099× | 45.498 | -0.258 |
| S1 + S2 + S3 | 634.545 | 1.135× | 45.086 | -0.669 |
| S1 + S2 + S3 + S4 | 611.283 | **1.178×** | 44.709 | -1.047 |

Enabling 50% sparsity across all four stages reduced measured end-to-end latency from:

```text
719.885 ms → 611.283 ms
```

corresponding to approximately:

```text
15.1% latency reduction
```

or:

```text
1.178× end-to-end speed-up
```

The corresponding GEN1 mAP reduction was approximately **1.047 percentage points**.

---

## Attention Speed-up vs. End-to-End Speed-up

The distinction between attention-level and whole-model acceleration is important.

At 50% sparsity, the measured sparse attention path provides approximately **2× attention speed-up** across individual RVT-T stages.

However, several major parts of the network remain dense.

These include:

```text
Convolution / Downsampling
MLP
Recurrent computation
FPN
YOLOX detection head
```

Consequently, the complete S1–S4 sparse model achieves a smaller but measurable **1.178× end-to-end speed-up**.

A publication-safe summary of the result is:

> Activity-driven sparsity provides approximately 2× measured self-attention speed-up at 50% sparsity across all four RVT-T stages on Raspberry Pi 5. Because non-attention components remain dense, the current S1–S4 configuration improves full-model latency by 1.178× while reducing GEN1 mAP by 1.047 percentage points without retraining.

---

## Raspberry Pi 5 Benchmark Protocol

The edge benchmark was performed using:

```text
Device: Raspberry Pi 5
Processor: Arm Cortex-A76
CPU cores used: 4
Batch size: 1
Event window: 50 ms
Input channels: 20
Original spatial resolution: 240 × 304
Model input after padding: 256 × 320
```

The benchmark used sequential GEN1 event representations and maintained recurrent model state between sequential frames.

Independent benchmark trials reset the recurrent state.

The final benchmark protocol used:

```text
Warm-up frames per trial: 20
Measured frames per trial: 100
Independent trials: 5
Primary statistic: median of trial medians
```

The exact Raspberry Pi 5 benchmark scripts and CPU software environment will be documented separately from the primary RVT environment.

---

## Installation

Sparse RVT-T retains the software dependency structure of the original RVT implementation.

### Conda

Python 3.9 and CUDA 11.8 were used by the original RVT environment.

```bash
conda create -y -n sparse-rvt python=3.9 pip
conda activate sparse-rvt
conda config --set channel_priority flexible

CUDA_VERSION=11.8

conda install -y h5py=3.8.0 blosc-hdf5-plugin=1.0.0 \
hydra-core=1.3.2 einops=0.6.0 torchdata=0.6.0 tqdm numba \
pytorch=2.0.0 torchvision=0.15.0 pytorch-cuda=$CUDA_VERSION \
-c pytorch -c nvidia -c conda-forge

python -m pip install pytorch-lightning==1.8.6 wandb==0.14.0 \
pandas==1.5.3 plotly==5.13.1 opencv-python==4.6.0.66 tabulate==0.9.0 \
pycocotools==2.0.6 bbox-visualizer==0.1.0 StrEnum==0.4.10
```

Detectron2 is optional but can accelerate COCO evaluation:

```bash
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'
```

Without Detectron2, the evaluation code automatically falls back to the Python implementation provided by `pycocotools`.

### Venv

Alternatively, create a Python virtual environment:

```bash
python -m venv sparse-rvt
source sparse-rvt/bin/activate

python -m pip install -r torch-req.txt --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

Detectron2 can optionally be installed in the activated environment:

```bash
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'
```

> **Note:** The Raspberry Pi 5 latency experiments used a separate CPU environment. The exact Raspberry Pi 5 benchmark environment and scripts will be documented separately from the main RVT environment.

---

## Dataset

Experiments were performed using the **Prophesee GEN1 Automotive Detection Dataset**.

The dataset is **not distributed with this repository**.

Users should obtain GEN1 through the appropriate dataset provider and prepare it according to the RVT preprocessing pipeline.

---

## Checkpoints

Large model checkpoints are intentionally excluded from Git history.

The original RVT-T pretrained checkpoint should be obtained from the official RVT project.

Sparse RVT-T checkpoints may be distributed separately from the source repository when required.

---

## Repository Structure

```text
Sparse-RVT-T/
├── callbacks/
├── config/
│   ├── model/
│   └── val.yaml
├── data/
├── loggers/
├── models/
│   ├── detection/
│   │   └── recurrent_backbone/
│   └── layers/
│       └── maxvit/
├── modules/
├── scripts/
├── utils/
├── train.py
├── validation.py
├── requirements.txt
├── torch-req.txt
├── LICENSE
└── README.md
```

### Main Sparse RVT-T Implementation Files

The primary activity-driven sparsity implementation is located in:

```text
models/detection/recurrent_backbone/maxvit_rnn.py
models/layers/maxvit/maxvit.py
```

Primary configuration files include:

```text
config/model/maxvit_yolox/default.yaml
config/val.yaml
```

---

## Reproducibility

The repository preserves the original RVT project structure while introducing the Sparse RVT-T modifications as a focused research extension.

For reproducible validation:

- deterministic experiment seeding is configured;
- activity-driven and random token selection are supported;
- sparsity can be enabled independently across RVT-T stages;
- the dense configuration remains available as the baseline;
- datasets and large checkpoints are intentionally kept outside Git history.

Hardware-specific benchmark scripts are maintained separately from the core model implementation.

---

## Relationship to Existing Sparse Event Transformers

Sparse computation has previously been investigated for event-based transformer architectures.

In particular, **Scene Adaptive Sparse Transformer (SAST)** introduced scene-adaptive sparse processing for event-based object detection and is closely related to the broader motivation of reducing unnecessary transformer computation.

Sparse RVT-T does **not** claim that token sparsification or sparse event transformers originate with this repository.

The focus of this project is the integration and experimental evaluation of an **activity-driven global Top-K sparse attention mechanism within the RVT-T architecture**, including stage-wise accuracy analysis and deployment-oriented latency measurements on resource-constrained edge hardware.

---

## Research Context

This work was developed during a research internship in the **Computer Architecture for Embedded Systems (CAES) group at the University of Twente**.

The broader research project was:

**Resource-Aware Event-Based Object Detection for Edge AI**

The work investigates trade-offs between:

- detection accuracy;
- computational sparsity;
- inference latency;
- memory behavior;
- hardware efficiency;
- edge-device deployment.

---

## Original RVT

Sparse RVT-T builds directly on the original **Recurrent Vision Transformers (RVT)** implementation and architecture.

If you use this repository, please also cite the original RVT work:

```bibtex
@inproceedings{gehrig2023recurrent,
  title={Recurrent Vision Transformers for Object Detection with Event Cameras},
  author={Gehrig, Mathias and Scaramuzza, Davide},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2023}
}
```

All credit for the original RVT architecture and implementation belongs to its original authors and contributors.

---

## License

This repository is derived from the original RVT project and retains its **MIT License**.

See `LICENSE` for details.

---

## Author and Supervision

**Istiaq Ahmed Anik** — Researcher / Master's Research Intern

**Dr. Amir Yousefzadeh** — Research Supervisor

Computer Architecture for Embedded Systems (CAES)
University of Twente, The Netherlands

Research interests include:

- energy-efficient Edge AI;
- event-based vision;
- neuromorphic computing;
- FPGA/ASIC AI acceleration;
- RISC-V accelerators;
- hardware-aware sparse neural networks.

---

## Status

The repository currently contains the core **Activity-Driven Sparse RVT-T** implementation and experimental configuration.

Additional reproducibility material, particularly the exact Raspberry Pi 5 benchmarking scripts and associated CPU environment information, will be added after verification of the original benchmark files.

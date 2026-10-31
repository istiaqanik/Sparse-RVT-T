# Sparse RVT-T

## Activity-Driven Sparse RVT-T for Efficient Event-Based Object Detection

**Sparse RVT-T** extends the **RVT-Tiny (RVT-T)** architecture from *Recurrent Vision Transformers for Object Detection with Event Cameras* (CVPR 2023) with **activity-driven dynamic sparsity** for reducing attention computation in event-based object detection.

The project investigates whether dynamically selecting the most active tokens can reduce the computational cost of RVT-T while preserving detection accuracy, with particular emphasis on deployment on resource-constrained edge hardware.

> **Important:** This repository is a research extension of the original RVT implementation by Mathias Gehrig and Davide Scaramuzza. It is **not** the official RVT repository.

---

## Overview

Event-camera data is naturally sparse in space and time. However, conventional neural networks and Transformers can still perform dense computation over their intermediate feature maps.

This project introduces an activity-driven sparse-attention path into RVT-T:

**Event representation → RVT-T feature extraction → Activity scoring → Global Top-K token selection → Sparse Window/Grid attention → Recurrent detection pipeline**

The implementation dynamically selects tokens according to feature activity and performs attention only on a packed subset of selected tokens.

The remaining RVT-T components, including convolutional processing, MLPs, recurrent units, FPN, and YOLOX detection head, remain dense.

---

## Activity-Driven Sparsity

For a selected RVT-T stage, feature activity is computed from the magnitude of the feature representation.

The most active tokens are selected using **Top-K selection**.

The resulting binary activity mask is propagated into the MaxViT attention blocks.

Selected tokens are then:

1. gathered from the original representation,
2. packed into a sparse batched representation,
3. processed using sparse attention,
4. scattered back to their original spatial positions.

Because RVT uses structured Window and Grid attention, the number of selected tokens can differ between attention partitions. The implementation therefore pads packed partitions up to the maximum number of active tokens in the batch of partitions (`Kmax`).

This means the practical sparse-attention execution cost is influenced by both the number of selected tokens and the packing/padding overhead.

---

## RVT-T Architecture

For the GEN1 experiments, RVT-T uses four recurrent backbone stages:

| Stage | Feature Resolution | Embedding Dimension | Tokens |
|------:|-------------------:|--------------------:|-------:|
| S1 | 64 × 80 | 32 | 5,120 |
| S2 | 32 × 40 | 64 | 1,280 |
| S3 | 16 × 20 | 128 | 320 |
| S4 | 8 × 10 | 256 | 80 |

At **50% sparsity**, the corresponding numbers of selected attention tokens are approximately:

| Stage | Dense Tokens | Active Tokens |
|------:|-------------:|--------------:|
| S1 | 5,120 | 2,560 |
| S2 | 1,280 | 640 |
| S3 | 320 | 160 |
| S4 | 80 | 40 |

The spatial feature-map dimensions themselves are unchanged.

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

Internally, the implementation uses a `retention` parameter.

For reporting experimental results, this repository uses **Sparsity (%)**:

| Sparsity | Tokens Retained |
|---------:|----------------:|
| 0% | 100% |
| 25% | 75% |
| 50% | 50% |
| 75% | 25% |

---

## GEN1 Detection Results

### S1 Activity-Driven Sparsity

| Sparsity | mAP | Δ mAP vs. Dense |
|---------:|----:|----------------:|
| 0% | 45.755 | — |
| 25% | 45.694 | −0.061 |
| 50% | 45.623 | −0.132 |
| 75% | 45.528 | −0.227 |

The results show that substantial attention sparsity can be introduced in the first RVT-T stage with relatively small degradation in GEN1 detection accuracy.

### Individual Stage Sparsification at 50%

| Sparse Stage | mAP | Δ mAP | Pi 5 Attention Speed-up |
|-------------:|----:|------:|------------------------:|
| S1 | 45.623 | −0.132 | 2.220× |
| S2 | 45.671 | −0.084 | 2.004× |
| S3 | 45.270 | −0.485 | 1.896× |
| S4 | 45.511 | −0.245 | 2.162× |

Among the four stages, **S2 showed the smallest accuracy degradation**, while S3 was the most sensitive to sparsification in these experiments.

---

## Raspberry Pi 5 Results

CPU latency measurements were performed on a Raspberry Pi 5 using four CPU threads and batch size 1.

For cumulative 50% sparsification:

| Sparse Stages | Full-Model Latency | Speed-up | GEN1 mAP |
|---------------|-------------------:|---------:|---------:|
| Dense | 719.885 ms | 1.000× | 45.755 |
| S1 | 682.472 ms | 1.055× | 45.623 |
| S1 + S2 | 655.280 ms | 1.099× | 45.498 |
| S1 + S2 + S3 | 634.545 ms | 1.134× | 45.086 |
| S1 + S2 + S3 + S4 | 611.283 ms | **1.178×** | 44.709 |

Sparsifying all four attention stages reduced measured full-model latency by approximately **15.1%** relative to the dense baseline.

The sparse attention path itself achieves approximately **2× speed-up** at 50% sparsity across the individual stages. The whole-model improvement is smaller because substantial computation remains in dense components such as MLPs, recurrent layers, FPN, and the detection head.

---

## Installation

The project retains the dependency structure of the original RVT implementation.

### Conda

```bash
conda create -y -n sparse-rvt python=3.9 pip
conda activate sparse-rvt
conda config --set channel_priority flexible

CUDA_VERSION=11.8

conda install -y h5py=3.8.0 blosc-hdf5-plugin=1.0.0 \
hydra-core=1.3.2 einops=0.6.0 torchdata=0.6.0 tqdm numba \
pytorch=2.0.0 torchvision=0.15.0 pytorch-cuda=$CUDA_VERSION \
-c pytorch -c nvidia -c conda-forge

python -m pip install -r requirements.txt
```

The original RVT installation instructions can also be followed for compatible environments.

---

## Dataset

Experiments were performed using the **Prophesee GEN1 Automotive Detection Dataset**.

The dataset is **not distributed with this repository**.

Users should obtain GEN1 through the appropriate dataset provider and prepare it according to the RVT preprocessing pipeline.

---

## Checkpoints

Large model checkpoints are intentionally excluded from Git history.

Pretrained Sparse RVT-T checkpoints may be distributed separately from the source repository.

The original RVT-T checkpoints should be obtained from the official RVT project.

---

## Repository Structure

```text
Sparse-RVT-T/
├── callbacks/
├── config/
├── data/
├── loggers/
├── models/
│   ├── detection/
│   └── layers/
├── modules/
├── scripts/
├── utils/
├── train.py
├── validation.py
├── requirements.txt
├── LICENSE
└── README.md
```

The main activity-driven sparsity implementation is located in:

```text
models/detection/recurrent_backbone/maxvit_rnn.py
models/layers/maxvit/maxvit.py
```

Relevant configuration changes are located in:

```text
config/model/maxvit_yolox/default.yaml
config/val.yaml
```

---

## Research Context

This work was developed during a research internship in the **Computer Architecture for Embedded Systems (CAES) group at the University of Twente** as part of the project:

**Resource-Aware Event-Based Object Detection for Edge AI**

The work focuses on the trade-off between:

- detection accuracy,
- computational sparsity,
- latency,
- memory,
- energy efficiency,
- and edge-deployment feasibility.

---

## Relationship to Existing Sparse Event Transformers

Sparse computation has previously been investigated for event-based Transformer architectures.

In particular, **Scene Adaptive Sparse Transformer (SAST, CVPR 2024)** introduces scene-adaptive window-token co-sparsification for event-based object detection.

Sparse RVT-T investigates a different implementation direction: **activity-driven global Top-K token selection integrated directly into the Window/Grid attention path of RVT-T**.

No claim is made that token sparsification or sparse event-based Transformer computation in general originates from this project.

---

## Original RVT

This repository is derived from the official implementation of:

**Mathias Gehrig and Davide Scaramuzza,
“Recurrent Vision Transformers for Object Detection with Event Cameras,”
CVPR 2023.**

```bibtex
@InProceedings{Gehrig_2023_CVPR,
  author    = {Gehrig, Mathias and Scaramuzza, Davide},
  title     = {Recurrent Vision Transformers for Object Detection With Event Cameras},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2023}
}
```

The original RVT source code and its MIT license remain acknowledged and preserved in this repository.

---

## License

This repository retains the **MIT License** from the original RVT implementation.

See `LICENSE` for the complete license text.

---

## Author

**Istiaq Ahmed Anik**

Research internship — Computer Architecture for Embedded Systems (CAES)
University of Twente, The Netherlands

Research interests:

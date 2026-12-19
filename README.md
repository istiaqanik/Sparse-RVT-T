# Sparse-RVT-T

**Activity-Guided Sparse Recurrent Vision Transformer for Efficient Event-Based Object Detection**

Sparse-RVT-T is a research extension of the Recurrent Vision Transformer (RVT) for event-based object detection. The project investigates how logical token sparsity translates into practical latency reduction on resource-constrained edge hardware.

This repository contains the implementation and experimental code used for the Sparse-RVT-T study targeting **IEEE MCSoC 2027**.

---

## Overview

Event cameras generate sparse, asynchronous visual information. However, neural networks processing event representations can still perform substantial dense computation.

Sparse-RVT-T introduces activity-guided token selection into RVT-T and studies the resulting accuracy-efficiency trade-off on an embedded CPU.

The study focuses on three questions:

1. How much latency reduction can activity-guided token sparsity provide on an embedded CPU?
2. Why does logical token sparsity not translate directly into proportional physical speedup?
3. Can sparsity be extended beyond attention to the token-wise MLP blocks to remove additional computational bottlenecks?

The central observation is that **logical token sparsity alone does not determine end-to-end speedup**. Kernel implementation, partition imbalance, padding, sparse bookkeeping, and remaining dense computation all affect realized latency.

---

## Method

### Activity-guided sparse attention

Tokens are ranked according to event activity. A configurable fraction of active tokens is retained for attention.

Sparse attention is applied across RVT stages S1-S4 using partition-level masks.

The sparse execution path performs:

```text
activity selection
      ↓
token gather
      ↓
QKV projection
      ↓
scaled dot-product attention (SDPA)
      ↓
output projection
      ↓
scatter to original token positions
```

---

### Matched full-token control

A controlled latency comparison is required because the original RVT-T dense attention implementation and the sparse implementation use different attention execution paths.

For the matched experiment, activity sparsity remains enabled at:

```text
retention = 1.0
```

All tokens are therefore retained while execution still follows the same sparse SDPA path used by lower-retention configurations.

The primary controlled comparison is therefore:

```text
100% retention
same gather/QKV/SDPA/projection/scatter path
                ↓
             versus
                ↓
50% activity-guided retention
same gather/QKV/SDPA/projection/scatter path
```

This control is used to separate token-sparsity effects from changes in the attention kernel or execution path.

---

### Partition-level sparsity analysis

Sparse attention operates on partitioned tokens.

For a nominal 50% retention ratio, the mean number of selected tokens can satisfy:

```text
Kmean = 0.5 × N
```

However, packed computation is affected by the maximum active-token count among partitions:

```text
Kmax
```

Partitions with fewer selected tokens are padded toward `Kmax`. Consequently, 50% logical token retention does not necessarily produce 50% physical attention work.

The M3 instrumentation records:

- `Kmin`
- `Kmean`
- `Kmax`
- padding utilization
- sparse preparation time
- attention compute time
- write-back time

Padding utilization is measured as:

```text
padding utilization = Kmean / Kmax
```

This analysis helps explain the gap between logical sparsity and realized CPU latency reduction.

---

### Sparse MLP execution

After sparse attention, the token-wise MLP remains a substantial dense computation.

Sparse-RVT-T therefore extends the same activity mask to the MLP blocks.

For active tokens:

```text
Norm → gather → MLP → scatter → residual
```

Inactive token positions receive no MLP residual update.

This removes an important remaining dense component and exposes the effect of Amdahl-style bottlenecks in sparse transformer execution.

---

## Experimental Scripts

The public experiment directory contains four core scripts.

### Matched attention-sparsity benchmark

```text
experiments/benchmark_rvt_multistage_5trials.py
```

Measures S1-S4 attention latency using the common sparse SDPA execution path.

`retention=1.0` provides the matched full-token control.

Lower retention values measure activity-guided attention sparsity while keeping the execution path consistent.

---

### Partition and padding analysis

```text
experiments/benchmark_rvt_m3_kstats.py
```

Measures partition-level `Kmin`, `Kmean`, `Kmax`, padding utilization, and sparse-attention component timing at 50% retention across S1-S4.

---

### Sparse-attention + sparse-MLP benchmark

```text
experiments/benchmark_rvt_m4_sparse_mlp_5trials.py
```

Measures end-to-end latency after extending activity-guided sparsity from attention to the token-wise MLP blocks.

---

### Full accuracy validation

```text
experiments/validation_m4_cpu.py
```

Runs full Gen1 validation for the sparse-attention + sparse-MLP model using the RVT streaming evaluation pipeline.

---

## Embedded Benchmark Platform

The primary deployment platform is a **Raspberry Pi 5**.

The tested benchmark environment uses:

- CPU inference
- batch size: 1
- 4 CPU inference threads
- FP32
- Python 3.13
- PyTorch 2.6.0+debian
- warm-up before measurement
- 100 measured frames per trial
- 5 independent trials for the main latency experiments

Reported latency statistics include:

- median latency
- mean latency
- standard deviation
- P95 latency
- throughput

---

## Current Reference Measurements

Historical measurements obtained during development are:

| Configuration | Median latency |
|---|---:|
| Original RVT-T dense implementation | ~719.9 ms |
| 50% sparse attention, S1-S4 | ~611.3 ms |
| 50% sparse attention + sparse MLP, S1-S4 | ~481.8 ms |

The final sparse-attention + sparse-MLP configuration is approximately **1.49× faster** than the original ~719.9 ms RVT-T timing:

```text
719.9 / 481.8 ≈ 1.49×
```

This corresponds to approximately a **33.1% reduction in latency**, not a 49% latency reduction.

The original dense and historical sparse-attention measurements should not be interpreted as a strict sparsity-only comparison because their attention execution paths differ.

The matched 100% retention experiment is provided to isolate the latency effect of token sparsity under a common SDPA-based execution path.

---

## Accuracy Validation

Full validation is performed on the **Prophesee Gen1** validation split using the pretrained RVT-T checkpoint.

The sparse-attention + sparse-MLP validation configuration uses:

- token retention: 0.5
- selection strategy: activity
- sparse stages: S1-S4
- sequence length: 21
- streaming evaluation
- evaluation batch size: 8
- CPU / FP32 evaluation

The final validation result will be reported after completion of the full validation run.

---

## Dataset and Checkpoints

The Prophesee Gen1 dataset and pretrained RVT checkpoints are **not redistributed** in this repository.

Users must obtain the dataset and checkpoint separately and provide their local paths to the experiment scripts.

Example:

```bash
PYTHONPATH="$PWD" python experiments/benchmark_rvt_multistage_5trials.py \
    --checkpoint /path/to/rvt-t.ckpt \
    --benchmark-data /path/to/gen1_pi_benchmark_128.npy \
    --retention 1.0
```

For the matched 50% attention-sparsity experiment:

```bash
PYTHONPATH="$PWD" python experiments/benchmark_rvt_multistage_5trials.py \
    --checkpoint /path/to/rvt-t.ckpt \
    --benchmark-data /path/to/gen1_pi_benchmark_128.npy \
    --retention 0.5
```

---

## Installation

Create a Python environment appropriate for your platform and install a compatible PyTorch build first.

Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

The Raspberry Pi experiments were performed using a Debian-packaged PyTorch 2.6.0 build. PyTorch is therefore not pinned to a distribution-specific build in `requirements.txt`.

---

## Repository Structure

```text
Sparse-RVT-T/
├── callbacks/
├── config/
├── data/
├── experiments/
│   ├── benchmark_rvt_m3_kstats.py
│   ├── benchmark_rvt_m4_sparse_mlp_5trials.py
│   ├── benchmark_rvt_multistage_5trials.py
│   └── validation_m4_cpu.py
├── figures/
├── loggers/
├── models/
├── modules/
├── results/
├── scripts/
├── utils/
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Reproducibility

The main latency experiments are designed to separate three effects:

1. **execution-path/kernel effects**
2. **attention token sparsity and partition-padding effects**
3. **remaining dense MLP computation**

This separation is important because operation-count reduction alone does not guarantee proportional end-to-end speedup on embedded hardware.

Final publication figures are generated from exported experimental results using reproducible plotting scripts.

---

## Attribution

Sparse-RVT-T builds upon the original **Recurrent Vision Transformer (RVT)** implementation.

The upstream RVT license is retained in this repository. Please also cite the original RVT work when using this code.

---

## Citation

Citation information for the Sparse-RVT-T paper will be added after publication.

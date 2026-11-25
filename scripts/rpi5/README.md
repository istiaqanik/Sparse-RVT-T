# Raspberry Pi 5 Benchmark Scripts

This directory contains the Raspberry Pi 5 CPU benchmarking scripts for the deployment-oriented latency evaluation of Sparse RVT-T.

The scripts cover dense RVT-T inference, activity-ranked sparse inference, and cumulative stage-wise sparsity evaluation.

## Benchmark Platform

The Raspberry Pi 5 experiments used the following setup:

- **Device:** Raspberry Pi 5
- **Processor:** Arm Cortex-A76
- **CPU threads:** 4
- **Batch size:** 1
- **Input:** sequential GEN1 event representations
- **Event window:** 50 ms
- **Input channels:** 20
- **Original spatial resolution:** 240 × 304
- **Model input after padding:** 256 × 320

The benchmark uses the pretrained RVT-T checkpoint and processes sequential event representations while carrying the recurrent model state between frames.

The recurrent state is reset before each independent benchmark trial.

## Benchmark Protocol

Each latency benchmark uses:

- 20 warm-up frames per trial
- 100 measured frames per trial
- 5 independent trials
- median latency calculated for each trial
- median of the five trial medians as the reported latency

Input conversion and spatial padding are performed outside the timed inference region.

PyTorch CPU inference uses four CPU threads.

## Benchmark Scripts

### `benchmark_rvt_dense.py`

Runs the dense RVT-T CPU latency benchmark.

### `benchmark_rvt_5trials.py`

Runs the five-trial benchmark for dense or activity-ranked sparse RVT-T.

Example:

```bash
python3 benchmark_rvt_5trials.py dense
python3 benchmark_rvt_5trials.py 50
```

The numeric argument represents the internal token-retention percentage.

Experimental results in the paper and main repository are reported using **Sparsity (%)**. For example, 50% retention corresponds to 50% sparsity.

### `benchmark_rvt_multistage_5trials.py`

Runs cumulative stage-wise activity-ranked sparse attention benchmarks.

Examples:

```bash
python3 benchmark_rvt_multistage_5trials.py 50 1
python3 benchmark_rvt_multistage_5trials.py 50 2
python3 benchmark_rvt_multistage_5trials.py 50 3
python3 benchmark_rvt_multistage_5trials.py 50 4
```

These correspond to:

- S1
- S1–S2
- S1–S3
- S1–S4

respectively.

## Raspberry Pi 5 Results

At 50% sparsity, the cumulative stage-wise measurements are:

| Sparse stages | Latency (ms) | Speed-up |
|---|---:|---:|
| Dense | 719.885 | 1.000× |
| S1 | 682.472 | 1.055× |
| S1–S2 | 655.280 | 1.099× |
| S1–S3 | 634.545 | 1.135× |
| S1–S4 | 611.283 | 1.178× |

Enabling activity-ranked sparse attention cumulatively across all four stages reduced measured end-to-end latency from **719.885 ms to 611.283 ms**, corresponding to a **1.178× speed-up**.

## Sparse RVT-T Configuration

Activity-driven sparsity is configured through the model configuration:

```yaml
activity_sparsity:
  enable: true
  retention: 0.5
  selection: activity
  stages: [1, 2, 3, 4]
```

The `stages` parameter specifies which RVT-T stages use activity-ranked sparse attention.

The current sparsification mechanism targets self-attention computation. Other components, including downsampling/convolution operations, MLP blocks, recurrent units, FPN, and the YOLOX detection head, remain dense.

## Reproducibility Note

These scripts preserve the benchmark procedure and configuration used for the Raspberry Pi 5 latency study and have been checked for compatibility with the current Sparse RVT-T implementation.

The original Raspberry Pi 5 hardware environment is no longer available for an additional rerun. Therefore, the numerical values reported above correspond to measurements recorded during the original experimental campaign rather than a subsequent reproduction run.

Hardware-specific results can depend on the software environment, CPU configuration, thermal conditions, and implementation details. The reported measurements should therefore be interpreted as results from the experimental platform used in this study.

## Related Implementation

The main activity-driven sparse RVT-T implementation is located in:

```text
models/detection/recurrent_backbone/maxvit_rnn.py
models/layers/maxvit/maxvit.py
```

The activity-sparsity configuration is defined in:

```text
config/model/maxvit_yolox/default.yaml
```

For the complete method, accuracy results, implementation details, and citation information, see the main repository README.

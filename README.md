# Sparse-RVT-T

**When Token Sparsity Meets Partition Padding: Partition-Aware Top-K for Sparse RVT-T Event-Based Object Detection on an Edge CPU**

Istiaq Ahmed Anik and Amirreza Yousefzadeh · University of Twente

Research code for a manuscript targeting MCSoC 2027. We use a pretrained RVT-T detector on Prophesee Gen1 without fine-tuning.

## Overview

Keeping half the tokens can still require a full-size attention matrix. In first-stage window attention, global selection retained 40 of 80 tokens per window on average, yet at least one window retained all 80 in every profiled frame. The batched implementation padded every window to that width.

At 50% retention, per-partition Top-K reduced median attention compute time by **59.8% in first-stage windows** and **22.2% in first-stage grids** versus global selection. With dense MLPs, Raspberry Pi 5 latency fell by **4.9%** (612.0 to 581.8 ms). On the full Gen1 validation split, GPU mAP fell by **0.33 points**, calculated before rounding.

With sparse MLPs and per-partition selection, latency fell by **33.4%** and monitored-rail energy per frame by **31.0%** versus the matched full-token control. Gen1 GPU mAP fell from **45.57 to 38.93**. The rail measurements exclude direct 5 V loads and do not capture total system energy.

## Method

### Activity-guided selection

At each stage S1–S4, the score for an output location is the sum of absolute input feature values over channels and the corresponding downsampling region. The input is a 20-channel event representation padded to 256 × 320. Each window or grid partition contains 8 × 10 tokens.

- **Global Top-K** selects the highest scoring positions across each stage. Window and grid attention rearrange the same spatial mask.
- **Per-partition Top-K** partitions the scores first. Window and grid attention independently select 40 of 80 tokens per partition at 50% retention. This can change which positions receive updates.
- **Sparse MLP** applies dense LayerNorm, gathers positions selected by the current attention block, evaluates the pretrained MLP, and scatters its outputs back. Inactive positions receive no MLP residual update. Recurrent operations remain dense.

### Matched full-token control

The original dense detector uses its original attention implementation. The full-token control runs all tokens through gather, QKV projection, scaled dot-product attention (SDPA), output projection and scatter. We compare sparse configurations against this control to separate the effect of token selection from the change in execution path.

### Partition-level sparsity analysis

For a batch of B partitions with N tokens each, let Kp be the active count in partition p and Kmax the largest count. Packed attention masks padded keys before softmax and discards padded query outputs.

| Quantity | Expression |
|---|---|
| Token-slot utilization | Kmean / Kmax |
| Quadratic utilization | sum(Kp²) / (B × Kmax²) |
| Padded pair count relative to dense | (Kmax / N)² |

We compute ratios per frame before averaging. These quantities describe tensor shapes. Hardware FLOPs, energy and latency require separate measurements.

In S1 window attention, global selection used 50% of packed token slots. Selected pairs accounted for 45.4% of dense pairs and padding brought the packed count to 100%. Per-partition selection used all packed slots and reduced the pair count to 25% of dense. Both reduced padding and changed token allocation contribute to the difference.

## Raspberry Pi 5 benchmarks

### Monitored inference and separate GPU validation (Table II)

| Variant | Pi latency (ms) | Pi rail energy (J/frame) | Gen1 GPU mAP (points) |
|---|---:|---:|---:|
| dense | 720.6 | 2.756 | 45.57 |
| global100 | 664.1 | 2.660 | 45.57 |
| global50 | 612.0 | 2.448 | 43.69 |
| per_partition50 | 581.8 | 2.339 | 43.37 |
| global50_mlp | 476.2 | 2.020 | 39.54 |
| per_partition50_mlp | 442.6 | 1.835 | 38.93 |

Table II and Figure 3 use the mean of five trial medians for latency and the mean of five trial means for energy from the same PMIC run. The separate timing-only run below gives 33.5% using a different aggregation.

Each trial starts with a fresh recurrent state. Detector timing, energy and component profiling carry state across 20 warm-up and 100 measured frames. Both partition diagnostics reset state after warm-up before measuring 100 frames.

### Supplementary latency-only run

Raspberry Pi 5, four CPU threads, FP32, batch size 1, Python 3.13 and PyTorch 2.6.0+debian. Each of five rounds ran all six variants in randomized order (seed 42). Each trial reset the recurrent state, then carried it across 20 warm-up and 100 timed frames. The timer covered the detector forward pass on prepared inputs. Data preparation and detection evaluation were excluded.

| Variant | Sparse MLP | Median (ms) | MAD (ms) | Trial range (ms) | Δ vs global100 |
|---|:---:|---:|---:|---:|---:|
| dense | Off | 719.0 | 0.5 | 718.4–719.9 | +8.7% |
| global100 | Off | 661.8 | 0.2 | 661.6–822.6 | Reference |
| global50 | Off | 610.0 | 1.1 | 608.9–779.0 | −7.8% |
| per_partition50 | Off | 579.8 | 0.3 | 579.5–752.4 | −12.4% |
| global50_mlp | On | 474.1 | 0.5 | 473.5–476.9 | −28.4% |
| per_partition50_mlp | On | 440.3 | 0.2 | 440.1–450.2 | −33.5% |

The median, unscaled median absolute deviation (MAD) and range summarize the five **trial medians**. Compute MAD as the median absolute distance from their median. The script's SD field reports standard deviation. Use the per-round medians for MAD and range. All trials were retained, including slow trials in rounds 1 and 2. Trial-end readings showed 2.4 GHz under the performance governor and 52.9–59.0 °C. Firmware reported no throttling flags. The cause of the slow trials remains unknown.

### Component profiling

Mean milliseconds per frame from a separate instrumented pass over 100 measured frames. These means can differ from the uninstrumented medians above.

| Variant | Attention | MLP core | Downsample + LSTM | FPN + head | Other | Total |
|---|---:|---:|---:|---:|---:|---:|
| dense | 226.4 | 283.2 | 64.5 | 139.9 | 6.2 | 720.3 |
| global100 | 164.2 | 283.1 | 64.1 | 139.3 | 12.1 | 662.9 |
| global50 | 111.3 | 283.4 | 64.1 | 139.3 | 12.1 | 610.0 |
| per_partition50 | 80.3 | 283.3 | 64.1 | 139.7 | 14.0 | 581.4 |
| global50_mlp | 114.8 | 142.6 | 63.9 | 139.6 | 14.1 | 475.0 |
| per_partition50_mlp | 80.4 | 142.6 | 64.0 | 139.7 | 15.9 | 442.6 |

Attention includes partitioning and reconstruction. MLP core excludes normalization, gathering and scattering. Other is the remaining forward-pass time. Totals use unrounded values.

## Energy and power profiling

Energy measurements were performed on the Raspberry Pi 5 using
the onboard PMIC telemetry exposed by `vcgencmd pmic_read_adc`.

### Measurement protocol

- Six configurations, five randomized interleaved rounds.
- Four CPU threads, FP32 inference and batch size 1.
- 20 warm-up frames and 100 measured frames per trial.
- 3,000 measured inference frames across 30 trials.
- PMIC sampling at a nominal frequency of 5 Hz.
- 60-second idle measurements before and after the benchmark.
- Trapezoidal integration over the measured inference interval.
- Performance governor and 2.4 GHz CPU frequency at trial boundaries.
- No firmware throttling flags were reported.

Power is calculated by summing voltage-current products for
the monitored PMIC rails. The average idle baseline was 1.948 W.

A separate monitoring pilot measured approximately 0.19%
latency overhead for the full-token control.

### Energy results

Values are means across five trials. Energy uncertainties
are sample standard deviations across trials.

| Variant | Power (W) | Energy (J/frame) | Above-idle energy (J/frame) | Energy (µJ/token) | Energy reduction vs global100 |
|---|---:|---:|---:|---:|---:|
| dense | 3.811 | 2.756 ± 0.099 | 1.347 | 202.65 | -3.61% |
| global100 | 3.996 | 2.660 ± 0.070 | 1.363 | 195.59 | Reference |
| global50 | 3.982 | 2.448 ± 0.054 | 1.251 | 360.05 | 7.96% |
| per_partition50 | 4.005 | 2.339 ± 0.044 | 1.201 | 344.01 | 12.06% |
| global50_mlp | 4.213 | 2.020 ± 0.048 | 1.086 | 297.12 | 24.05% |
| per_partition50_mlp | 4.135 | 1.835 ± 0.035 | 0.970 | 269.78 | 31.03% |

### Key findings

- Global Top-K at 50% retention reduces energy per frame by
  only 7.96% relative to the matched full-token control.
- Partition-aware selection reduces energy per frame by
  4.45% relative to global selection at the same retention.
- With sparse MLP enabled, partition-aware selection reduces
  energy per frame by 9.20% relative to global selection.
- Combining partition-aware attention and sparse MLP reduces
  energy per frame by 31.03% and above-idle energy by 28.82%
  relative to the matched full-token control.
- The partition-aware variants consume less energy per frame
  than their corresponding global-selection variants in all
  five interleaved rounds.

These results demonstrate that logical token sparsity does not
translate proportionally into runtime or energy savings.
Average power alone is also insufficient to characterize
inference energy efficiency.

### Energy normalization and measurement limitations

Energy per token is calculated by dividing monitored-rail
inference energy by the number of logically retained
attention-token instances across all four stages, counting
window and grid attention separately.

The denominator is 13,600 token instances per frame for
full-token configurations and 6,800 for half-retention
configurations.

This metric includes the energy of the entire detector
forward pass, including dense operations. It is not an
isolated measurement of attention-token processing energy
and does not count physically padded token slots.

The reported energy covers monitored PMIC rail outputs,
not total board input energy. Conversion losses and
unmonitored loads may not be captured. Above-idle energy
is estimated by subtracting the measured idle baseline.

Accuracy was evaluated separately on GPU. Energy and latency
were measured on the Raspberry Pi CPU.

## Accuracy validation

Full Prophesee Gen1 validation on an NVIDIA RTX 4060 Ti, FP32 with TF32 disabled. Each configuration processed 429 sequences in 2,349 batches using eight streams and 21-frame chunks. Confidence threshold was 0.1 and NMS threshold was 0.45. COCO-style mAP is reported in points over IoU thresholds 0.50 to 0.95 in increments of 0.05.

| Variant | AP | AP50 | AP75 | AP small | AP medium | AP large |
|---|---:|---:|---:|---:|---:|---:|
| dense | 45.57 | 70.34 | 48.86 | 38.24 | 52.05 | 54.29 |
| global100 | 45.57 | 70.34 | 48.86 | 38.24 | 52.05 | 54.29 |
| global50 | 43.69 | 66.69 | 47.24 | 35.90 | 50.95 | 47.19 |
| per_partition50 | 43.37 | 66.13 | 46.71 | 35.67 | 50.36 | 50.44 |
| global50_mlp | 39.54 | 61.26 | 42.26 | 33.80 | 46.13 | 19.40 |
| per_partition50_mlp | 38.93 | 59.71 | 41.75 | 33.22 | 45.57 | 20.75 |

Differences are calculated before rounding. Dense and full-token metrics agree to two decimal places. With per-partition selection, sparse MLP reduced large-object AP by 29.68 points. The cause remains open. Tied activity scores can yield different masks across devices. The accuracy results describe GPU execution and the latency results describe Pi execution. Even the fastest configuration exceeds the 50 ms input interval.

## Installation

From the repository root, activate a Python environment with a compatible PyTorch build. Install the remaining dependencies.

~~~bash
python -m pip install -r requirements.txt
~~~

## Dataset and checkpoints

Obtain the pretrained Gen1 RVT-T checkpoint and the preprocessed Gen1 data separately. Use only a trusted checkpoint because the scripts load legacy checkpoint objects. For validation, GEN1 must point to the dataset root containing val/. For the Pi experiments, supply a NumPy array of at least 120 ordered frames with shape [frames, 20, height, width] compatible with the 256 × 320 padding target. The reported benchmark used the first 120 frames of gen1_pi_benchmark_128.npy. Changing the frame sample can change occupancy and timing.

~~~bash
export GEN1="/absolute/path/to/gen1"
export CKPT="/absolute/path/to/rvt-t.ckpt"
export FRAMES="/absolute/path/to/gen1_pi_benchmark_128.npy"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
~~~

## Reproducibility

Run the following commands separately from the repository root. Keep unrelated workloads idle during latency measurements.

### 1. Verify packed attention on CPU

~~~bash
python pi_checks.py verify --checkpoint "$CKPT" --benchmark-data "$FRAMES"
~~~

The test checks empty and mixed partitions, finite SDPA outputs and all four half-retention variants against a dense masked reference over six recurrent frames. Both paths must select identical masks. The reported run passed all 24 frame comparisons with absolute and relative tolerances of 1e-4. Maximum absolute differences were 9.54e-6 for attention and 9.16e-5 for detector outputs and recurrent states.

### 2. Measure interleaved latency and component times

~~~bash
python pi_checks.py latency --checkpoint "$CKPT" --benchmark-data "$FRAMES"
python pi_checks.py profile --checkpoint "$CKPT" --benchmark-data "$FRAMES"
~~~

### 3. Measure partition counts and attention compute time

~~~bash
python experiments/benchmark_rvt_m3_kstats.py --checkpoint "$CKPT" --benchmark-data "$FRAMES" --threads 4 --warmup 20 --frames 100
python experiments/benchmark_rvt_per_partition_topk.py --checkpoint "$CKPT" --benchmark-data "$FRAMES" --threads 4 --warmup 20 --frames 100
~~~

These scripts time preparation, QKV + SDPA + output projection, and write-back separately. The per-module compute timer covers a narrower scope than the attention column in the component profile.

### 4. Smoke-test all six variants on CPU

~~~bash
bash experiments/run_validation_matrix_smoke_pi.sh "$GEN1" "$CKPT"
~~~

One batch per configuration checks the pipeline. Subset AP depends on stream composition and should be kept separate from full validation.

### 5. Run full validation on GPU

~~~bash
bash experiments/run_validation_matrix_cognimachina.sh "$GEN1" "$CKPT" all 0
~~~

The third argument may also be a single variant from the tables. The fourth selects the GPU index. Check the resolved configuration, precision and batch count in the logs. The launcher can skip runs with a completion marker. Preserve previous logs separately before changing inputs or switching from a limited run to full validation.

### 6. Measure inference energy on Raspberry Pi 5

The energy scripts reuse the initialization in `pi_checks.py`
and currently use its default relative paths:

- Checkpoint: `../VT/checkpoints/gen1/rvt-t.ckpt`
- Benchmark data: `../gen1_sample/gen1_pi_benchmark_128.npy`

Arrange the files accordingly before running the scripts.
The energy scripts do not currently expose independent
checkpoint or benchmark-data command-line arguments.

Run the monitoring-overhead pilot:

~~bash
PYTHONPATH=. python -u pi_energy_pilot.py
~~

Run the complete interleaved energy benchmark:

~~bash
PYTHONPATH=. python -u pi_energy_interleaved.py
~~

The scripts require Raspberry Pi firmware support for
`vcgencmd pmic_read_adc`.

The full benchmark writes timestamped results under
`experiments/logs/energy_<timestamp>/`.

The archived measurements are available in
[`results/energy_20261223/`](results/energy_20261223/).

## Reproducing the manuscript figures and tables

The CSV files support plotting without model inference or a Gen1 download.

### Experimental results

| File | Description | Manuscript |
|---|---|---|
| `results/partition_statistics.csv` | Partition occupancy, quadratic utilization and attention timing | Table I, Figure 2(a) |
| `results/latency_interleaved.csv` | All 30 interleaved trial medians and hardware readings | Supplementary timing-only run |
| `results/gen1_validation.csv` | Full Gen1 GPU validation for six configurations | Table II, Figure 3 |
| `results/component_profile.csv` | Mean inference latency by computational component | Figure 2(b) |
| `results/energy_20261223/energy_summary.csv` | Aggregated energy, power and latency statistics | Table II, Figure 3 |
| `results/energy_20261223/energy_interleaved.csv` | All 30 interleaved energy trials | Table II trial data |
| `results/energy_20261223/` | Raw power samples, frame latencies, idle baselines and metadata | Reproducibility |

Partition statistics were transcribed from 100-frame profiling outputs at their reported precision. The energy archive includes frame timings, rail samples and summary values.

### Plotting dependencies

The figures were reproduced using R 4.2.2 and ggplot2 3.4.3.
The grid package is included with R.

Install ggplot2 if required:

```r
install.packages("ggplot2")
```

### Generate the figures

Run from the repository root:

```bash
Rscript scripts/quadratic_work.R
Rscript scripts/component_breakdown.R
Rscript scripts/energy_profile.R
Rscript scripts/accuracy_latency_energy.R
```

The scripts read the corresponding CSV files and export vector
PDF and high-resolution PNG figures into `figures/`.

Figure 2(b) uses a separate instrumented component profiling pass. The manuscript uses TikZ for Figure 1 and larger print labels for Figure 2. Figure 3 reports Gen1 mAP in points on the vertical axis. The energy profile is supplementary.

## Repository structure

| Location | Purpose |
|---|---|
| pi_checks.py | Masked-reference checks, interleaved timings and component profiling |
| pi_energy_pilot.py | PMIC power sampler and monitoring-overhead pilot |
| pi_energy_interleaved.py | Interleaved energy benchmark across all six variants |
| results/energy_20261223/ | Archived energy benchmark measurements |
| experiments/ | Validation launchers, occupancy analysis and individual benchmarks |
| models/ | Recurrent backbone, partitioned attention and sparse MLP |
| config/ | Model, experiment and dataset settings |
| data/ and modules/ | Streaming data and detection evaluation |
| utils/ | Input padding and supporting utilities |

## Attribution

Sparse-RVT-T builds upon the original **Recurrent Vision Transformer (RVT)** implementation.

The upstream RVT license is retained in this repository. Please also cite the original RVT work when using this code.

## Citation

Istiaq Ahmed Anik and Amirreza Yousefzadeh, “When Token Sparsity Meets Partition Padding: Partition-Aware Top-K for Sparse RVT-T Event-Based Object Detection on an Edge CPU.” Research manuscript targeting MCSoC 2027. Publication details will be added when available.

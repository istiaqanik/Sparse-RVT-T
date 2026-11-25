# Raspberry Pi 5 benchmark scripts — reconstructed and repository-validated

These scripts were reconstructed from the project's Oct. 22–23, 2026
benchmark conversation and checked against the current Sparse-RVT-T source
tree on 25 Nov 2026.

## Provenance

They are **not byte-identical recovered files from the Raspberry Pi 5**.
Do not describe them that way in the paper or repository.

The benchmark settings and core code paths were preserved in the project
conversation. The current repository was then checked to verify:

- `activity_sparsity.enable`, `.retention`, `.selection`, and `.stages`
  exist in `config/model/maxvit_yolox/default.yaml`;
- `YoloXDetector` is imported from
  `models.detection.yolox_extension.models.detector`;
- `InputPadderFromShape` is imported from `utils.padding`;
- `YoloXDetector.forward(...)` returns `(outputs, losses, states)`;
- the recurrent backbone consumes the activity-sparsity stage list;
- no Raspberry Pi benchmark scripts currently exist in the repository.

## Recorded benchmark protocol

- Raspberry Pi 5 / Arm Cortex-A76 CPU
- 4 PyTorch CPU threads
- batch size 1
- 128 sequential GEN1 event representations
- input `(20, 240, 304)` per frame, padded to `(20, 256, 320)`
- official RVT-T checkpoint at `checkpoints/gen1/rvt-t.ckpt`
- strict checkpoint loading after stripping the `mdl.` prefix
- recurrent state carried across sequential frames
- recurrent state reset before each independent trial
- 20 warm-up frames
- 100 timed frames per trial
- 5 trials
- primary statistic: median of trial medians

## Files

### `benchmark_rvt_dense.py`
Single dense streaming latency run. Kept mainly as a historical/simple
baseline script.

### `benchmark_rvt_5trials.py`
Five-trial benchmark reconstructed from the preserved chat code. It accepts:

```bash
python3 benchmark_rvt_5trials.py dense
python3 benchmark_rvt_5trials.py 100
python3 benchmark_rvt_5trials.py 75
python3 benchmark_rvt_5trials.py 50
python3 benchmark_rvt_5trials.py 25
```

The numeric values are **retention percentages**, matching the internal model
configuration. Paper/README results should continue to be reported as
sparsity percentages.

### `benchmark_rvt_multistage_5trials.py`
Cumulative-stage benchmark. The preserved full-stage command was:

```bash
python3 benchmark_rvt_multistage_5trials.py 50
```

which defaults to S1–S4.

For reproducibility, this repository-ready version adds an optional final-stage
argument rather than requiring manual edits:

```bash
python3 benchmark_rvt_multistage_5trials.py 50 1   # S1
python3 benchmark_rvt_multistage_5trials.py 50 2   # S1-S2
python3 benchmark_rvt_multistage_5trials.py 50 3   # S1-S3
python3 benchmark_rvt_multistage_5trials.py 50 4   # S1-S4
```

This CLI convenience is a post-recovery cleanup; the recorded experiment
procedure changed the `stages` list between cumulative runs.

## Recorded cumulative 50% sparsity results

The internal retention argument was 50%, corresponding to 50% sparsity:

| Configuration | Latency (ms) | Speed-up |
|---|---:|---:|
| Dense | 719.885 | 1.000x |
| S1 | 682.472 | 1.055x |
| S1-S2 | 655.280 | 1.099x |
| S1-S3 | 634.545 | 1.135x |
| S1-S4 | 611.283 | 1.178x |

## Important limitation

These scripts have been statically checked against the current repository and
Python syntax-compiled. They have **not been rerun on the original Raspberry
Pi 5**, so the historical numerical results above remain recorded experimental
results rather than newly reproduced measurements.

Recommended repository location:

```text
scripts/rpi5/
```


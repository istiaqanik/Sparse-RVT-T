import argparse
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from models.detection.yolox_extension.models.detector import YoloXDetector
from utils.padding import InputPadderFromShape


# ============================================================
# Command-line arguments
# ============================================================

parser = argparse.ArgumentParser(
    description=(
        "Benchmark Sparse RVT-T with activity-guided sparse attention "
        "and sparse MLP execution."
    )
)

parser.add_argument(
    "--checkpoint",
    type=Path,
    required=True,
    help="Path to the pretrained RVT-T checkpoint (.ckpt).",
)

parser.add_argument(
    "--benchmark-data",
    type=Path,
    required=True,
    help="Path to the Gen1 benchmark NumPy file.",
)

parser.add_argument(
    "--threads",
    type=int,
    default=4,
    help="Number of CPU inference threads (default: 4).",
)

parser.add_argument(
    "--retention",
    type=float,
    default=0.5,
    help="Activity-token retention ratio (default: 0.5).",
)

parser.add_argument(
    "--warmup",
    type=int,
    default=20,
    help="Warm-up frames per trial (default: 20).",
)

parser.add_argument(
    "--repeats",
    type=int,
    default=100,
    help="Measured frames per trial (default: 100).",
)

parser.add_argument(
    "--trials",
    type=int,
    default=5,
    help="Number of independent benchmark trials (default: 5).",
)

args = parser.parse_args()


# ============================================================
# Runtime configuration
# ============================================================

torch.set_num_threads(args.threads)

if not 0.0 < args.retention <= 1.0:
    raise ValueError("--retention must be in the interval (0, 1].")

if not args.checkpoint.is_file():
    raise FileNotFoundError(
        f"Checkpoint not found: {args.checkpoint}"
    )

if not args.benchmark_data.is_file():
    raise FileNotFoundError(
        f"Benchmark data not found: {args.benchmark_data}"
    )

WARMUP = args.warmup
REPEATS = args.repeats
TRIALS = args.trials


# ============================================================
# Repository paths
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[1]

default_cfg_path = (
    REPO_ROOT / "config/model/maxvit_yolox/default.yaml"
)

tiny_cfg_path = (
    REPO_ROOT / "config/experiment/gen1/tiny.yaml"
)


# ============================================================
# Model configuration
# ============================================================

default_cfg = OmegaConf.load(default_cfg_path)
tiny_cfg = OmegaConf.load(tiny_cfg_path)

model_cfg = OmegaConf.merge(
    default_cfg.model,
    tiny_cfg.model,
)

model_cfg.backbone.in_res_hw = [256, 320]
model_cfg.backbone.partition_split_32 = 1
model_cfg.backbone.stage.attention.partition_size = [8, 10]
model_cfg.head.num_classes = 2

model_cfg.backbone.activity_sparsity.enable = True
model_cfg.backbone.activity_sparsity.retention = args.retention
model_cfg.backbone.activity_sparsity.selection = "activity"
model_cfg.backbone.activity_sparsity.stages = [1, 2, 3, 4]


# ============================================================
# Model
# ============================================================

model = YoloXDetector(model_cfg)

# Enable sparse MLP execution on every Window/Grid attention
# block that exposes the sparse_mlp switch.
sparse_mlp_blocks = 0

for module in model.modules():
    if hasattr(module, "sparse_mlp"):
        module.sparse_mlp = True
        sparse_mlp_blocks += 1

print(
    "Sparse-MLP blocks enabled:",
    sparse_mlp_blocks,
)


# ============================================================
# Checkpoint
# ============================================================

checkpoint = torch.load(
    args.checkpoint,
    map_location="cpu",
    weights_only=False,
)

state_dict = {
    key[len("mdl."):]: value
    for key, value in checkpoint["state_dict"].items()
    if key.startswith("mdl.")
}

model.load_state_dict(
    state_dict,
    strict=True,
)

model.eval()


# ============================================================
# Benchmark data
# ============================================================

data = np.load(args.benchmark_data)

required_frames = WARMUP + REPEATS

if len(data) < required_frames:
    raise ValueError(
        f"Benchmark file contains {len(data)} frames, "
        f"but {required_frames} are required."
    )

padder = InputPadderFromShape(
    desired_hw=(256, 320)
)

frames = []

for idx in range(required_frames):

    tensor = (
        torch.from_numpy(data[idx])
        .float()
        .unsqueeze(0)
    )

    tensor = padder.pad_tensor_ev_repr(tensor)

    frames.append(tensor)


# ============================================================
# Benchmark
# ============================================================

label = (
    "RVT-T + Activity Top-K "
    f"{int(args.retention * 100)}% / S1-S4 "
    "+ Sparse MLP"
)

trial_medians = []
trial_means = []
all_times = []

print()
print(
    f"=== {label} / CPU benchmark ==="
)
print(
    "Input: real Gen1, batch=1, [20,256,320]"
)
print(
    "CPU threads:",
    torch.get_num_threads(),
)
print(
    "Warmup per trial:",
    WARMUP,
)
print(
    "Timed frames per trial:",
    REPEATS,
)
print(
    "Trials:",
    TRIALS,
)


for trial in range(TRIALS):

    # Reset recurrent state for each independent trial.
    states = None

    # --------------------------------------------------------
    # Warm-up
    # --------------------------------------------------------

    with torch.inference_mode():

        for idx in range(WARMUP):

            _, _, states = model(
                frames[idx],
                previous_states=states,
            )

    # --------------------------------------------------------
    # Timed inference
    # --------------------------------------------------------

    times_ms = []

    with torch.inference_mode():

        for idx in range(
            WARMUP,
            WARMUP + REPEATS,
        ):

            start = time.perf_counter()

            _, _, states = model(
                frames[idx],
                previous_states=states,
            )

            end = time.perf_counter()

            times_ms.append(
                (end - start) * 1000.0
            )

    times_ms = np.asarray(
        times_ms,
        dtype=np.float64,
    )

    median_ms = float(
        np.median(times_ms)
    )

    mean_ms = float(
        np.mean(times_ms)
    )

    std_ms = float(
        np.std(times_ms)
    )

    p95_ms = float(
        np.percentile(times_ms, 95)
    )

    fps = 1000.0 / median_ms

    trial_medians.append(
        median_ms
    )

    trial_means.append(
        mean_ms
    )

    all_times.extend(
        times_ms.tolist()
    )

    print()
    print(
        f"Trial {trial + 1}/{TRIALS}"
    )
    print(
        f"  median : {median_ms:.3f} ms"
    )
    print(
        f"  mean   : {mean_ms:.3f} ms"
    )
    print(
        f"  SD     : {std_ms:.3f} ms"
    )
    print(
        f"  P95    : {p95_ms:.3f} ms"
    )
    print(
        f"  FPS    : {fps:.3f}"
    )


# ============================================================
# Aggregate statistics
# ============================================================

trial_medians = np.asarray(
    trial_medians,
    dtype=np.float64,
)

all_times = np.asarray(
    all_times,
    dtype=np.float64,
)

median_of_trial_medians = float(
    np.median(trial_medians)
)

trial_median_mean = float(
    np.mean(trial_medians)
)

trial_median_std = float(
    np.std(trial_medians)
)

overall_median = float(
    np.median(all_times)
)

overall_mean = float(
    np.mean(all_times)
)

overall_std = float(
    np.std(all_times)
)

overall_p95 = float(
    np.percentile(all_times, 95)
)

throughput_fps = (
    1000.0 / median_of_trial_medians
)


# ============================================================
# Final report
# ============================================================

print()
print("=" * 60)
print("FINAL BENCHMARK RESULT")
print("=" * 60)

print(
    f"Configuration              : {label}"
)

print(
    f"CPU threads                : {args.threads}"
)

print(
    f"Retention                  : {args.retention:.3f}"
)

print(
    f"Median of trial medians    : "
    f"{median_of_trial_medians:.3f} ms"
)

print(
    f"Trial-median mean +/- SD   : "
    f"{trial_median_mean:.3f} +/- "
    f"{trial_median_std:.3f} ms"
)

print(
    f"Overall median             : "
    f"{overall_median:.3f} ms"
)

print(
    f"Overall mean +/- SD        : "
    f"{overall_mean:.3f} +/- "
    f"{overall_std:.3f} ms"
)

print(
    f"Overall P95                : "
    f"{overall_p95:.3f} ms"
)

print(
    f"Throughput                 : "
    f"{throughput_fps:.3f} FPS"
)

print("=" * 60)

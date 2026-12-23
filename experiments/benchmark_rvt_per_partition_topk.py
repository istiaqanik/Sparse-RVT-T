import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from models.detection.yolox_extension.models.detector import YoloXDetector
from models.layers.maxvit.maxvit import SelfAttentionCl
from models.detection.recurrent_backbone.maxvit_rnn import MaxVitAttentionPairCl
from utils.padding import InputPadderFromShape


# ============================================================
# Command-line arguments
# ============================================================

parser = argparse.ArgumentParser(
    description=(
        "Profile partition-level K statistics, padding utilization, "
        "and sparse-attention component timing for RVT-T with "
        "50% activity-guided token retention across stages S1-S4."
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
    "--warmup",
    type=int,
    default=20,
    help="Number of warm-up frames (default: 20).",
)

parser.add_argument(
    "--frames",
    type=int,
    default=100,
    help="Number of measured frames (default: 100).",
)

args = parser.parse_args()


# ============================================================
# Argument validation
# ============================================================

if args.threads < 1:
    raise ValueError(
        "--threads must be at least 1."
    )

if args.warmup < 0:
    raise ValueError(
        "--warmup must be non-negative."
    )

if args.frames < 1:
    raise ValueError(
        "--frames must be at least 1."
    )

if not args.checkpoint.is_file():
    raise FileNotFoundError(
        f"Checkpoint not found: {args.checkpoint}"
    )

if not args.benchmark_data.is_file():
    raise FileNotFoundError(
        f"Benchmark data not found: {args.benchmark_data}"
    )


# ============================================================
# Runtime configuration
# ============================================================

torch.set_num_threads(args.threads)

WARMUP_FRAMES = args.warmup
NUM_FRAMES = args.frames

RETENTION = 0.50
SPARSE_STAGES = [1, 2, 3, 4]


# ============================================================
# Repository paths
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[1]

default_cfg_path = (
    REPO_ROOT
    / "config"
    / "model"
    / "maxvit_yolox"
    / "default.yaml"
)

tiny_cfg_path = (
    REPO_ROOT
    / "config"
    / "experiment"
    / "gen1"
    / "tiny.yaml"
)


# ============================================================
# Model configuration
# ============================================================

default_cfg = OmegaConf.load(
    default_cfg_path
)

tiny_cfg = OmegaConf.load(
    tiny_cfg_path
)

model_cfg = OmegaConf.merge(
    default_cfg.model,
    tiny_cfg.model,
)

model_cfg.backbone.in_res_hw = [256, 320]
model_cfg.backbone.partition_split_32 = 1

model_cfg.backbone.stage.attention.partition_size = [
    8,
    10,
]

model_cfg.head.num_classes = 2


# ============================================================
# Activity-guided sparsity configuration
# ============================================================

model_cfg.backbone.activity_sparsity.enable = True
model_cfg.backbone.activity_sparsity.retention = RETENTION
model_cfg.backbone.activity_sparsity.selection = "activity"
model_cfg.backbone.activity_sparsity.stages = SPARSE_STAGES


# ============================================================
# Model
# ============================================================

model = YoloXDetector(
    model_cfg
)

# Enable independent activity Top-K selection inside every Window-SA
# and Grid-SA partition. This switch exists only in this diagnostic
# script; the validated global Top-K benchmark remains unchanged.
num_partition_pairs = 0

for module in model.modules():
    if isinstance(module, MaxVitAttentionPairCl):
        module.per_partition_topk = True
        num_partition_pairs += 1

print(
    "Per-partition Top-K attention pairs:",
    num_partition_pairs,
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
# Enable M3 profiling
# ============================================================

modules = []

for name, module in model.named_modules():

    if isinstance(
        module,
        SelfAttentionCl,
    ):
        module.m3_profile = True
        module.m3_records.clear()
        module.m3_timing_records.clear()

        modules.append(
            (name, module)
        )

print(
    "M3 attention modules:",
    len(modules),
)


# ============================================================
# Gen1 benchmark data
# ============================================================

data = np.load(
    args.benchmark_data
)

required_frames = (
    WARMUP_FRAMES
    + NUM_FRAMES
)

if len(data) < required_frames:
    raise ValueError(
        f"Benchmark file contains {len(data)} frames, "
        f"but {required_frames} are required."
    )

padder = InputPadderFromShape(
    desired_hw=(256, 320)
)


# ============================================================
# Experiment information
# ============================================================

print()
print(
    "=== M3 PROFILING CONFIGURATION ==="
)

print(
    f"Retention        : {RETENTION:.2f}"
)

print(
    "Sparse stages    : S1-S4"
)

print(
    f"CPU threads      : {args.threads}"
)

print(
    f"Warm-up frames   : {WARMUP_FRAMES}"
)

print(
    f"Measured frames  : {NUM_FRAMES}"
)


# ============================================================
# Warm-up
# ============================================================

# Warm-up must not contribute to the diagnostic records.
for _, module in modules:
    module.m3_profile = False

states = None

with torch.inference_mode():

    for index in range(
        WARMUP_FRAMES
    ):

        x = (
            torch.from_numpy(
                data[index]
            )
            .float()
            .unsqueeze(0)
        )

        x = padder.pad_tensor_ev_repr(
            x
        )

        _, _, states = model(
            x,
            previous_states=states,
        )


# ============================================================
# Reset state and diagnostic records
# ============================================================

states = None

for _, module in modules:

    module.m3_records.clear()
    module.m3_timing_records.clear()
    module.m3_profile = True


# ============================================================
# Measured profiling run
# ============================================================

with torch.inference_mode():

    for index in range(
        WARMUP_FRAMES,
        WARMUP_FRAMES + NUM_FRAMES,
    ):

        x = (
            torch.from_numpy(
                data[index]
            )
            .float()
            .unsqueeze(0)
        )

        x = padder.pad_tensor_ev_repr(
            x
        )

        _, _, states = model(
            x,
            previous_states=states,
        )


# ============================================================
# K-statistics summary
# ============================================================

print()
print(
    "=== M3 K STATISTICS: "
    "50% RETENTION / S1-S4 ==="
)

print(
    "Frames:",
    NUM_FRAMES,
)

print(
    "Columns: module | calls | B | N | "
    "Kmin(avg) | Kmean(avg) | Kmax(avg) | "
    "padding_util | quad_eff | padded_vs_dense"
)


for name, module in modules:

    records = np.asarray(
        module.m3_records,
        dtype=np.float64,
    )

    if records.size == 0:
        print(
            f"{name} | no M3 records"
        )
        continue

    B = records[:, 0]
    N = records[:, 1]
    kmean = records[:, 2]
    kmax = records[:, 3]
    kmin = records[:, 4]
    quadratic_work = records[:, 5]

    # Fraction of padded Kmax slots that correspond
    # to real active tokens.
    #
    # At exactly 50% logical retention:
    #
    #     Kmean = 0.5 * N
    #
    # However, physical sparse-attention computation
    # operates at the largest active-token count Kmax
    # within the packed partition batch. Therefore,
    # imbalance between partitions creates padding and
    # reduces effective sparse-compute utilization.
    util = np.divide(
        kmean,
        kmax,
        out=np.zeros_like(kmean),
        where=kmax != 0,
    )

    # Ideal variable-length quadratic attention work:
    #     sum_p K_p^2
    #
    # Actual padded batch proxy:
    #     B * Kmax^2
    #
    # Dense reference:
    #     B * N^2
    padded_quadratic_work = B * (kmax ** 2)
    dense_quadratic_work = B * (N ** 2)

    quadratic_efficiency = np.divide(
        quadratic_work,
        padded_quadratic_work,
        out=np.zeros_like(quadratic_work),
        where=padded_quadratic_work != 0,
    )

    padded_vs_dense = np.divide(
        padded_quadratic_work,
        dense_quadratic_work,
        out=np.zeros_like(padded_quadratic_work),
        where=dense_quadratic_work != 0,
    )

    print(
        f"{name} | "
        f"calls={len(records)} | "
        f"B={B.mean():.1f} | "
        f"N={N.mean():.1f} | "
        f"Kmin={kmin.mean():.2f} | "
        f"Kmean={kmean.mean():.2f} | "
        f"Kmax={kmax.mean():.2f} | "
        f"util={100.0 * util.mean():.2f}% | "
        f"quad_eff={100.0 * quadratic_efficiency.mean():.2f}% | "
        f"padded_vs_dense={100.0 * padded_vs_dense.mean():.2f}%"
    )


# ============================================================
# Sparse-attention component timing
# ============================================================

print()
print(
    "=== M3 SPARSE-ATTENTION COMPONENT TIMING ==="
)

print(
    "Times are diagnostic per-call CPU wall times in ms."
)

print(
    "prep = argsort + index/gather + "
    "valid-mask construction"
)

print(
    "compute = QKV + SDPA + output projection"
)

print(
    "writeback = dense allocation + scatter"
)

print(
    "Columns: module | prep mean/median | "
    "compute mean/median | "
    "writeback mean/median | "
    "measured total mean"
)


for name, module in modules:

    timing = np.asarray(
        module.m3_timing_records,
        dtype=np.float64,
    )

    if timing.size == 0:
        print(
            f"{name} | no timing records"
        )
        continue

    prep = timing[:, 0]
    compute = timing[:, 1]
    writeback = timing[:, 2]

    total = (
        prep
        + compute
        + writeback
    )

    print(
        f"{name} | "
        f"prep="
        f"{prep.mean():.3f}/"
        f"{np.median(prep):.3f} | "
        f"compute="
        f"{compute.mean():.3f}/"
        f"{np.median(compute):.3f} | "
        f"writeback="
        f"{writeback.mean():.3f}/"
        f"{np.median(writeback):.3f} | "
        f"total_mean="
        f"{total.mean():.3f}"
    )

import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from models.detection.yolox_extension.models.detector import YoloXDetector
from models.detection.recurrent_backbone.maxvit_rnn import (
    MaxVitAttentionPairCl,
)
from utils.padding import InputPadderFromShape


parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--benchmark-data", type=Path, required=True)
args = parser.parse_args()

if not args.checkpoint.is_file():
    raise FileNotFoundError(args.checkpoint)

if not args.benchmark_data.is_file():
    raise FileNotFoundError(args.benchmark_data)

torch.manual_seed(42)
torch.set_num_threads(4)

repo_root = Path(__file__).resolve().parents[1]

default_cfg = OmegaConf.load(
    repo_root / "config/model/maxvit_yolox/default.yaml"
)
tiny_cfg = OmegaConf.load(
    repo_root / "config/experiment/gen1/tiny.yaml"
)

model_cfg = OmegaConf.merge(
    default_cfg.model,
    tiny_cfg.model,
)

model_cfg.backbone.in_res_hw = [256, 320]
model_cfg.backbone.partition_split_32 = 1
model_cfg.backbone.stage.attention.partition_size = [8, 10]
model_cfg.backbone.activity_sparsity.enable = True
model_cfg.backbone.activity_sparsity.retention = 1.0
model_cfg.backbone.activity_sparsity.selection = "activity"
model_cfg.backbone.activity_sparsity.stages = [1, 2, 3, 4]
model_cfg.head.num_classes = 2

model = YoloXDetector(model_cfg)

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

model.load_state_dict(state_dict, strict=True)
model.eval()

data = np.load(args.benchmark_data, mmap_mode="r")

frame = (
    torch.from_numpy(np.asarray(data[0]))
    .float()
    .unsqueeze(0)
)

padder = InputPadderFromShape(desired_hw=(256, 320))
frame = padder.pad_tensor_ev_repr(frame)


def configure(sparse, per_partition, sparse_mlp):
    model.backbone.activity_sparsity_enable = sparse
    model.backbone.activity_sparsity_retention = 1.0

    mlp_blocks = 0
    attention_pairs = 0

    for module in model.modules():
        if hasattr(module, "sparse_mlp"):
            module.sparse_mlp = sparse_mlp
            mlp_blocks += 1

        if isinstance(module, MaxVitAttentionPairCl):
            module.per_partition_topk = per_partition
            attention_pairs += 1

    assert mlp_blocks == 8
    assert attention_pairs == 4


def collect_tensors(value):
    tensors = []

    if torch.is_tensor(value):
        tensors.append(value.detach().cpu())
    elif isinstance(value, (tuple, list)):
        for item in value:
            tensors.extend(collect_tensors(item))
    elif isinstance(value, dict):
        for key in sorted(value):
            tensors.extend(collect_tensors(value[key]))

    return tensors


def run(name, sparse, per_partition, sparse_mlp):
    configure(sparse, per_partition, sparse_mlp)

    with torch.inference_mode():
        outputs, _, states = model(
            frame,
            previous_states=None,
        )

    tensors = collect_tensors((outputs, states))

    if not tensors:
        raise RuntimeError(f"{name}: no output tensors collected")

    for index, tensor in enumerate(tensors):
        if not torch.isfinite(tensor).all():
            raise RuntimeError(
                f"{name}: non-finite tensor at index {index}"
            )

    print(
        f"{name}: PASS | tensors={len(tensors)} | "
        f"output_shape={tuple(outputs.shape)}"
    )

    return tensors


def compare(reference_name, reference, candidate_name, candidate,
            atol, rtol, required):
    if len(reference) != len(candidate):
        raise RuntimeError(
            f"{reference_name} and {candidate_name}: "
            "different tensor counts"
        )

    max_abs = 0.0
    mean_abs_values = []
    close = True

    for ref_tensor, cand_tensor in zip(reference, candidate):
        if ref_tensor.shape != cand_tensor.shape:
            raise RuntimeError(
                f"{reference_name} and {candidate_name}: "
                "different tensor shapes"
            )

        difference = (ref_tensor - cand_tensor).abs()

        if difference.numel():
            max_abs = max(
                max_abs,
                float(difference.max().item()),
            )
            mean_abs_values.append(
                float(difference.mean().item())
            )

        close = close and torch.allclose(
            ref_tensor,
            cand_tensor,
            atol=atol,
            rtol=rtol,
        )

    mean_abs = (
        sum(mean_abs_values) / len(mean_abs_values)
        if mean_abs_values else 0.0
    )

    status = "PASS" if close else (
        "FAIL" if required else "INFO"
    )

    print(
        f"{reference_name} vs {candidate_name}: {status} | "
        f"max_abs={max_abs:.8g} | "
        f"mean_abs={mean_abs:.8g} | "
        f"atol={atol} | rtol={rtol}"
    )

    if required and not close:
        raise RuntimeError(
            f"Required equivalence failed: "
            f"{reference_name} vs {candidate_name}"
        )


dense = run(
    "dense",
    sparse=False,
    per_partition=False,
    sparse_mlp=False,
)

global100 = run(
    "global100",
    sparse=True,
    per_partition=False,
    sparse_mlp=False,
)

per_partition100 = run(
    "per_partition100",
    sparse=True,
    per_partition=True,
    sparse_mlp=False,
)

global100_mlp = run(
    "global100_mlp",
    sparse=True,
    per_partition=False,
    sparse_mlp=True,
)

per_partition100_mlp = run(
    "per_partition100_mlp",
    sparse=True,
    per_partition=True,
    sparse_mlp=True,
)

# Dense uses the original attention implementation while global100
# uses SDPA, so report their difference without making it a hard gate.
compare(
    "dense",
    dense,
    "global100",
    global100,
    atol=1e-4,
    rtol=1e-4,
    required=False,
)

# These comparisons use the same sparse-attention implementation and
# should be equivalent when every token is active.
compare(
    "global100",
    global100,
    "per_partition100",
    per_partition100,
    atol=1e-5,
    rtol=1e-5,
    required=True,
)

compare(
    "global100",
    global100,
    "global100_mlp",
    global100_mlp,
    atol=1e-5,
    rtol=1e-5,
    required=True,
)

compare(
    "per_partition100",
    per_partition100,
    "per_partition100_mlp",
    per_partition100_mlp,
    atol=1e-5,
    rtol=1e-5,
    required=True,
)

print("Required sparse-path equivalence checks passed.")

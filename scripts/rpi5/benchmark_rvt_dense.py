"""
Raspberry Pi 5 RVT-T benchmark script reconstructed from the project's
Oct. 22-23, 2026 ChatGPT benchmark session.

IMPORTANT PROVENANCE NOTE
-------------------------
This file is a reconstruction from the code/settings recorded in that chat.
It should NOT be described as a byte-identical recovery of the lost Pi file.

Recorded benchmark environment/method:
- Raspberry Pi 5 CPU
- torch.set_num_threads(4)
- official Gen1 RVT-T checkpoint
- real 128-frame Gen1 benchmark sequence
- input (128, 20, 240, 304), padded to (1, 20, 256, 320)
- recurrent state carried frame-to-frame and reset between trials
- 20 warm-up frames
- 100 timed frames
- 5 trials for the 5-trial scripts
"""

import time
import numpy as np
import torch
from omegaconf import OmegaConf

from utils.padding import InputPadderFromShape
from models.detection.yolox_extension.models.detector import YoloXDetector

torch.set_num_threads(4)

WARMUP = 20
REPEATS = 100

# Configuration recorded in the original benchmark chat.
default_cfg = OmegaConf.load("config/model/maxvit_yolox/default.yaml")
tiny_cfg = OmegaConf.load("config/experiment/gen1/tiny.yaml")
model_cfg = OmegaConf.merge(default_cfg.model, tiny_cfg.model)

model_cfg.backbone.in_res_hw = [256, 320]
model_cfg.backbone.partition_split_32 = 1
model_cfg.backbone.stage.attention.partition_size = [8, 10]
model_cfg.head.num_classes = 2

# Dense baseline: disable the added activity-sparsity path.
if "activity_sparsity" in model_cfg.backbone:
    model_cfg.backbone.activity_sparsity.enable = False

model = YoloXDetector(model_cfg)

ckpt = torch.load(
    "checkpoints/gen1/rvt-t.ckpt",
    map_location="cpu",
    weights_only=False,
)
state_dict = {
    k[len("mdl."):]: v
    for k, v in ckpt["state_dict"].items()
    if k.startswith("mdl.")
}
model.load_state_dict(state_dict, strict=True)
model.eval()

data = np.load("../gen1_sample/gen1_pi_benchmark_128.npy")
padder = InputPadderFromShape(desired_hw=(256, 320))

# Padding/conversion is intentionally outside the timed region.
frames = []
for i in range(data.shape[0]):
    x = torch.from_numpy(data[i]).unsqueeze(0).float()
    x = padder.pad_tensor_ev_repr(x)
    frames.append(x)

states = None
latencies_ms = []
outputs = None

with torch.inference_mode():
    # Warm-up; recurrent state is intentionally carried across frames.
    for i in range(WARMUP):
        outputs, _, states = model(frames[i], previous_states=states)

    # Timed streaming inference.
    for j in range(REPEATS):
        i = (WARMUP + j) % len(frames)
        t0 = time.perf_counter()
        outputs, _, states = model(frames[i], previous_states=states)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

lat = np.asarray(latencies_ms, dtype=np.float64)

print("RVT-T dense")
print(f"Frames timed: {len(lat)}")
print(f"Median latency: {np.median(lat):.3f} ms")
print(f"Mean latency:   {np.mean(lat):.3f} ms")
print(f"Std latency:    {np.std(lat):.3f} ms")
print(f"P95 latency:    {np.percentile(lat, 95):.3f} ms")
print(f"Min latency:    {np.min(lat):.3f} ms")
print(f"Max latency:    {np.max(lat):.3f} ms")
print(f"FPS (1/median): {1000.0 / np.median(lat):.3f}")
if outputs is not None:
    print("Output shape:", tuple(outputs.shape))

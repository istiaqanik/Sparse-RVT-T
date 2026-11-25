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

import sys
import time
import numpy as np
import torch
from omegaconf import OmegaConf

from utils.padding import InputPadderFromShape
from models.detection.yolox_extension.models.detector import YoloXDetector

torch.set_num_threads(4)

WARMUP = 20
REPEATS = 100
TRIALS = 5

if len(sys.argv) not in (2, 3):
    raise SystemExit(
        "Usage: python3 benchmark_rvt_multistage_5trials.py "
        "100|75|50|25 [last_stage=1..4]"
    )

try:
    r = int(sys.argv[1])
    last_stage = int(sys.argv[2]) if len(sys.argv) == 3 else 4
except ValueError:
    raise SystemExit(
        "Usage: python3 benchmark_rvt_multistage_5trials.py "
        "100|75|50|25 [last_stage=1..4]"
    )

if last_stage not in (1, 2, 3, 4):
    raise SystemExit("last_stage must be 1, 2, 3, or 4")

if r not in (100, 75, 50, 25):
    raise SystemExit(
        "Usage: python3 benchmark_rvt_multistage_5trials.py 100|75|50|25"
    )

retention = r / 100.0
stage_label = "S1" if last_stage == 1 else f"S1-S{last_stage}"
label = (
    f"RVT-T + Activity Top-K {int(retention * 100)}% / {stage_label}"
)

default_cfg = OmegaConf.load("config/model/maxvit_yolox/default.yaml")
tiny_cfg = OmegaConf.load("config/experiment/gen1/tiny.yaml")
model_cfg = OmegaConf.merge(default_cfg.model, tiny_cfg.model)

model_cfg.backbone.in_res_hw = [256, 320]
model_cfg.backbone.partition_split_32 = 1
model_cfg.backbone.stage.attention.partition_size = [8, 10]
model_cfg.head.num_classes = 2

model_cfg.backbone.activity_sparsity.enable = True
model_cfg.backbone.activity_sparsity.retention = retention
model_cfg.backbone.activity_sparsity.selection = "activity"

# The recorded all-stage run used [1, 2, 3, 4]. The optional CLI argument
# reproduces the recorded cumulative S1, S1-S2, S1-S3, and S1-S4 procedure
# without manually editing this file between runs.
model_cfg.backbone.activity_sparsity.stages = list(
    range(1, last_stage + 1)
)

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

frames = []
for i in range(data.shape[0]):
    x = torch.from_numpy(data[i]).unsqueeze(0).float()
    x = padder.pad_tensor_ev_repr(x)
    frames.append(x)

trial_medians = []
last_output = None

with torch.inference_mode():
    for trial in range(TRIALS):
        states = None

        for i in range(WARMUP):
            last_output, _, states = model(frames[i], previous_states=states)

        latencies_ms = []
        for j in range(REPEATS):
            i = (WARMUP + j) % len(frames)
            t0 = time.perf_counter()
            last_output, _, states = model(
                frames[i], previous_states=states
            )
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        med = float(np.median(latencies_ms))
        trial_medians.append(med)
        print(f"Trial {trial + 1}/{TRIALS}: median = {med:.3f} ms")

trial_medians = np.asarray(trial_medians, dtype=np.float64)

print()
print(label)
print(f"Trials: {TRIALS}")
print(f"Median of trial medians: {np.median(trial_medians):.3f} ms")
print(f"Mean of trial medians:   {np.mean(trial_medians):.3f} ms")
print(f"Std of trial medians:    {np.std(trial_medians):.3f} ms")
print(f"Min trial median:        {np.min(trial_medians):.3f} ms")
print(f"Max trial median:        {np.max(trial_medians):.3f} ms")
if last_output is not None:
    print("Output shape:", tuple(last_output.shape))

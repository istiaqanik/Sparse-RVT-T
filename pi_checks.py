"""Run from the Sparse-RVT-T root using PYTHONPATH=. python pi_checks.py MODE."""
import sys, time, json, statistics, random, math
from pathlib import Path
from collections import defaultdict, Counter
from contextlib import contextmanager
import numpy as np
import torch
from omegaconf import OmegaConf
from models.detection.yolox_extension.models.detector import YoloXDetector
from models.layers.maxvit.maxvit import PartitionAttentionCl, SelfAttentionCl
from models.detection.recurrent_backbone.maxvit_rnn import MaxVitAttentionPairCl
from utils.padding import InputPadderFromShape

import argparse

parser = argparse.ArgumentParser(
    description="Sparse RVT-T verification, latency and component profiling."
)

parser.add_argument(
    "mode",
    choices=["verify", "latency", "profile"]
)

parser.add_argument(
    "--checkpoint",
    type=Path,
    default=Path("../VT/checkpoints/gen1/rvt-t.ckpt"),
    help="Path to the pretrained RVT-T checkpoint."
)

parser.add_argument(
    "--benchmark-data",
    type=Path,
    default=Path("../gen1_sample/gen1_pi_benchmark_128.npy"),
    help="Path to the Gen1 benchmark NumPy file."
)

args = parser.parse_args()
mode = args.mode

if not args.checkpoint.is_file():
    parser.error(f"Checkpoint not found: {args.checkpoint}")

if not args.benchmark_data.is_file():
    parser.error(f"Benchmark data not found: {args.benchmark_data}")
if mode not in ('latency','verify','profile'):
    raise SystemExit('Choose latency, verify or profile')
torch.set_num_threads(4)
torch.manual_seed(42)
cfg = OmegaConf.merge(OmegaConf.load('config/model/maxvit_yolox/default.yaml').model,
                      OmegaConf.load('config/experiment/gen1/tiny.yaml').model)
cfg.backbone.in_res_hw = [256,320]
cfg.backbone.partition_split_32 = 1
cfg.backbone.stage.attention.partition_size = [8,10]
cfg.head.num_classes = 2
sp = cfg.backbone.activity_sparsity
sp.enable, sp.retention, sp.selection, sp.stages = True, .5, 'activity', [1,2,3,4]
model = YoloXDetector(cfg)
ck = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
model.load_state_dict({k[4:]:v for k,v in ck['state_dict'].items() if k.startswith('mdl.')},strict=True)
del ck
model.eval()
pairs = [m for m in model.modules() if isinstance(m,MaxVitAttentionPairCl)]
blocks = [m for m in model.modules() if isinstance(m,PartitionAttentionCl)]
assert len(pairs)==4 and len(blocks)==8
data = np.load(args.benchmark_data, mmap_mode='r')
pad = InputPadderFromShape(desired_hw=(256,320))
frames = [pad.pad_tensor_ev_repr(torch.tensor(x,dtype=torch.float32).unsqueeze(0))
          for x in data[:(6 if mode=='verify' else 120)]]
variants = ['dense','global100','global50','per_partition50','global50_mlp','per_partition50_mlp']
def select(v):
    b = model.backbone
    b.activity_sparsity_enable = v!='dense'
    b.activity_sparsity_retention = 1. if v in ('dense','global100') else .5
    for m in pairs: m.per_partition_topk = v.startswith('per_partition')
    for m in blocks:
        m.sparse_mlp = v.endswith('_mlp')
        m.self_attn.m3_profile = False

def thermal():
    root = Path('/sys/devices/system/cpu/cpu0/cpufreq')
    return [(p.read_text().strip() if p.exists() else None) for p in
            (Path('/sys/class/thermal/thermal_zone0/temp'),root/'scaling_cur_freq',root/'scaling_governor')]

def trial(v, profiling=False):
    select(v)
    state = None
    samples = []
    assert len(frames)==120
    for i,x in enumerate(frames):
        totals.clear()
        start = time.perf_counter_ns()
        out,_,state = model(x,previous_states=state)
        elapsed = (time.perf_counter_ns()-start)/1e6
        if i>=20:
            samples.append(elapsed)
            if profiling:
                parts = dict(totals)
                parts['other'] = elapsed-sum(parts.values())
                parts['total'] = elapsed
                profiles.append(parts)
    assert torch.isfinite(out).all()
    return samples

totals = Counter()
profiles = []
@contextmanager
def timed(obj,name,label):
    original = getattr(obj,name)
    def call(*args,**kwargs):
        start = time.perf_counter_ns()
        result = original(*args,**kwargs)
        totals[label] += (time.perf_counter_ns()-start)/1e6
        return result
    setattr(obj,name,call)
    try: yield
    finally: setattr(obj,name,original)

def profile():
    from contextlib import ExitStack
    with ExitStack() as stack:
        for b in blocks:
            for name in ('_partition_attn','_partition_attn_sparse'):
                stack.enter_context(timed(b,name,'attention'))
            stack.enter_context(timed(b.mlp,'forward','mlp_core'))
        for stage in model.backbone.stages:
            stack.enter_context(timed(stage.downsample_cf2cl,'forward','downsample'))
            stack.enter_context(timed(stage.lstm,'forward','recurrent'))
        for name in ('fpn','yolox_head'):
            stack.enter_context(timed(getattr(model,name),'forward',name))
        for v in variants:
            profiles.clear()
            trial(v,True)
            keys = set().union(*profiles)
            print(v,'mean ms', {k:round(statistics.mean(p.get(k,0) for p in profiles),4)
                                for k in sorted(keys)},flush=True)
            print('profile_rows',v,json.dumps(profiles))

def latency():
    stats = defaultdict(list)
    rng = random.Random(42)
    for i in range(5):
        for v in rng.sample(variants,len(variants)):
            print('begin',i+1,v,'mC,kHz,governor',thermal(),flush=True)
            times = trial(v)
            med = statistics.median(times)
            stats[v].append(med)
            print('end',i+1,v,med,thermal(),flush=True)
            print('raw_ms',v,json.dumps(times))
    for v in variants:
        print('RESULT',v,'median_ms',statistics.median(stats[v]),'SD_ms',statistics.stdev(stats[v]))

def reference(self,x,mask):
    # All N queries and keys. No packing, sorting or scatter.
    B,C = x.shape[0],x.shape[-1]
    valid = mask.reshape(B,-1).bool()
    q,k,v = self.qkv(x.reshape(B,-1,C)).reshape(B,-1,self.num_heads,3*self.dim_head).transpose(1,2).chunk(3,-1)
    scores = (q @ k.transpose(-2,-1))/math.sqrt(self.dim_head)
    scores.masked_fill_(~valid[:,None,None,:],float('-inf'))
    scores[~valid.any(1)] = 0
    y = (scores.softmax(-1) @ v).transpose(1,2).reshape(B,-1,C)
    return self.proj(y).masked_fill(~valid[:,:,None],0).reshape_as(x)

def tensors(obj):
    if torch.is_tensor(obj): yield obj
    elif isinstance(obj,(list,tuple)):
        for t in obj: yield from tensors(t)
    elif isinstance(obj,dict):
        for k in sorted(obj): yield from tensors(obj[k])
    elif obj is not None: raise TypeError(type(obj))

def compare(a,b):
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-4)
    return (a-b).abs().max().item()

def verify():
    original = SelfAttentionCl.forward_sparse
    sdpa = torch.nn.functional.scaled_dot_product_attention
    counts = Counter()
    def inspected(*args,**kwargs):
        result = sdpa(*args,**kwargs)
        assert torch.isfinite(result).all(), 'nonfinite SDPA output'
        counts['sdpa'] += 1
        return result
    torch.nn.functional.scaled_dot_product_attention = inspected
    try:
        for block in blocks:
            m = block.self_attn
            x = torch.randn(4,8,10,m.num_heads*m.dim_head)
            for sizes in ([0,1,79,80],[0,0,0,0]):
                mask = (torch.arange(80)[None,:]<torch.tensor(sizes)[:,None]).reshape(4,8,10)
                compare(original(m,x,mask),reference(m,x,mask))
        assert counts['sdpa']>=8
        print('PASS empty and mixed partitions, SDPA finite')
        for v in variants[2:]:
            select(v)
            packed_state = ref_state = None
            for i,x in enumerate(frames):
                masks = []
                errors = []
                def checked(m,x,mask):
                    masks.append(mask.clone())
                    y = original(m,x,mask)
                    errors.append(compare(y,reference(m,x,mask)))
                    return y
                SelfAttentionCl.forward_sparse = checked
                y,_,packed_state = model(x,previous_states=packed_state)
                assert len(masks)==8
                def dense(m,x,mask):
                    if not torch.equal(mask,masks.pop(0)):
                        raise ValueError('Recurrent paths selected different masks at frame '+str(i))
                    return reference(m,x,mask)
                SelfAttentionCl.forward_sparse = dense
                z,_,ref_state = model(x,previous_states=ref_state)
                assert not masks
                err = [compare(a,b) for a,b in zip(tensors((y,packed_state)),tensors((z,ref_state)),strict=True)]
                print('PASS',v,i,'max abs attention',max(errors),'output/state',max(err),flush=True)
    finally:
        SelfAttentionCl.forward_sparse = original
        torch.nn.functional.scaled_dot_product_attention = sdpa

print('PyTorch',torch.__version__,mode,'threads',torch.get_num_threads())
with torch.inference_mode():
    {'latency':latency,'verify':verify,'profile':profile}[mode]()

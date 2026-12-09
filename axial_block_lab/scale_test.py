"""Same-parameter wall-clock comparison at several batch sizes."""
import time, torch
import torch.nn as nn
from model import GPT
torch.set_float32_matmul_precision("high"); torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"

def build(name):
    if name == "std_h1152":
        return GPT(65, 256, 512, 4, 4, arch="std", mlp_hidden=1152).to(dev)
    return GPT(65, 256, 512, 4, 4, arch="axial", mlp_hidden=2048, n_slot=4,
               share_slot=True, slot_mlp=False).to(dev)

def bench(m, B, T=256, iters=15):
    x = torch.randint(0, 65, (B, T), device=dev)
    y = torch.randint(0, 65, (B, T), device=dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    for _ in range(4):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, l = m(x, y)
        l.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(iters):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, l = m(x, y)
        l.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1e3

print(f"{'batch':>6s} {'tokens':>7s} {'std_h1152 ms':>13s} {'axial_shared ms':>16s} "
      f"{'ratio':>6s} {'std ktok/s':>11s} {'axial ktok/s':>13s}")
for B in (8, 16, 32, 64):
    a = build("std_h1152"); b = build("axial_shared")
    ta = bench(a, B); tb = bench(b, B)
    print(f"{B:6d} {B*256:7d} {ta:13.1f} {tb:16.1f} {tb/ta:6.2f} "
          f"{B*256/ta:11.1f} {B*256/tb:13.1f}")
    del a, b
    torch.cuda.empty_cache()

"""Long-context latency scaling for full vs GHA (after the main sweep)."""
import time
import torch
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, build_layer_types

dev = "cuda"
torch.set_float32_matmul_precision("high")

def bench(tag, layer_types, coarse, T, B, iters=8):
    torch.manual_seed(0)
    m = GPT(65, 128, 6, 4, seq_len=T, layer_types=layer_types,
            group_size=5, local_groups=2, coarse_mode=coarse).to(dev)
    x = torch.randint(0, 65, (B, T), device=dev)
    y = torch.randint(0, 65, (B, T), device=dev)
    opt = m.configure_optimizers(1e-3, 0.01)
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = m(x, y)
        loss.backward()
        opt.step()
    for _ in range(2):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    print(f"T={T:5d} B={B:2d} {tag:10s} {dt*1000:7.2f} ms  {B*T/dt:8.0f} tok/s  "
          f"peak={torch.cuda.max_memory_allocated()/2**20:6.0f} MiB  "
          f"flops/tok={m.flops_per_token(T)/1e6:.3f}M  pairs={m.attention_pairs(T)/1e6:.2f}M", flush=True)

for T, B in [(2560, 2), (3840, 2)]:
    for tag, lt, cm in [
        ("full", build_layer_types(6, "full"), "token"),
        ("gha-summary", build_layer_types(6, "gha"), "summary"),
        ("gha-token", build_layer_types(6, "gha"), "token"),
    ]:
        bench(tag, lt, cm, T, B)

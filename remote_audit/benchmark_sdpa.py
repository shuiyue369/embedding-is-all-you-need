import time
import warnings
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

warnings.filterwarnings("ignore")
B, S, H, T, D = 8, 4, 8, 340, 64
q0 = torch.randn(B, S, H, T, D, device="cuda", dtype=torch.bfloat16)
k0 = torch.randn_like(q0)
v0 = torch.randn_like(q0)


def run(mode, steps=20):
    q = q0.clone().requires_grad_(True)
    k = k0.clone().requires_grad_(True)
    v = v0.clone().requires_grad_(True)
    if mode == "4d":
        q = q.reshape(B * S, H, T, D)
        k = k.reshape(B * S, H, T, D)
        v = v.reshape(B * S, H, T, D)
    for i in range(steps + 5):
        for p in (q, k, v):
            p.grad = None
        if mode == "4d":
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if i == 0 and mode == "4d":
            with torch.no_grad():
                ref = F.scaled_dot_product_attention(q0, k0, v0, is_causal=True)
                got = out.reshape(B, S, H, T, D)
                print("4D vs 5D max diff:", (got - ref).abs().max().item())
        out.float().square().mean().backward()
        if i == 4:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / steps
    print(mode, f"{elapsed * 1000:.2f} ms fwd+bwd", f"peak {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")


run("5d")
run("4d")

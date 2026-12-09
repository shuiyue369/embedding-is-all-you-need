import time, torch
import torch.nn as nn, torch.nn.functional as F
from model import SlotAttn, BlockCtxAttn, MLP, CausalMHA
torch.set_float32_matmul_precision("high"); torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"
B, T, S, C = 32, 256, 4, 128

def timeit(fn, iters=20, warm=5):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1e3

def bench_mod(name, mod, shape):
    mod = mod.to(dev)
    x = torch.randn(*shape, device=dev, requires_grad=True)
    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = mod(x)
        loss = y.float().pow(2).mean()
        loss.backward()
        x.grad = None
        for p in mod.parameters():
            p.grad = None
    print(f"{name:26s} {timeit(step):7.2f} ms (fwd+bwd)")

bench_mod("SlotAttn nh=4",        SlotAttn(S, C, 4),        (B, T, S, C))
bench_mod("SlotAttn nh=1",        SlotAttn(S, C, 1),        (B, T, S, C))
bench_mod("CtxAttn shared nh=4",  BlockCtxAttn(S, C, 4, True),  (B, T, S, C))
bench_mod("CtxAttn split  nh=4",  BlockCtxAttn(S, C, 4, False), (B, T, S, C))
bench_mod("CtxAttn shared nh=1",  BlockCtxAttn(S, C, 1, True),  (B, T, S, C))
bench_mod("MLP 512->2048->512",   MLP(512, 2048),           (B, T, 512))
bench_mod("MLP 128->512->128",    MLP(128, 512),            (B, T, S, C))
bench_mod("Std MHA 512/4head",    CausalMHA(512, 4),        (B, T, 512))
bench_mod("Linear 512->1536",     nn.Linear(512, 1536, bias=False), (B, T, 512))

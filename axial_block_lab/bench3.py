import time, math, torch
import torch.nn as nn, torch.nn.functional as F
torch.set_float32_matmul_precision("high"); torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"
B, T, S, C = 32, 256, 4, 128

def timeit(fn, iters=20, warm=5):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1e3

class SlotManual(nn.Module):
    """nh=1 manual attention over the S slot axis (no SDPA)."""
    def __init__(self, S, C):
        super().__init__()
        self.qkv = nn.Linear(C, 3*C, bias=False); self.proj = nn.Linear(C, C, bias=False)
    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        sc = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        att = F.softmax(sc, dim=-1)
        y = torch.matmul(att, v)
        return self.proj(y)

class SlotQKfree(nn.Module):
    """no softmax-free variant: just to see the GEMM floor"""
    def __init__(self, S, C):
        super().__init__()
        self.qkv = nn.Linear(C, 3*C, bias=False); self.proj = nn.Linear(C, C, bias=False)
    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        sc = torch.matmul(q, k.transpose(-1, -2))
        y = torch.matmul(sc, v)
        return self.proj(y)

for name, mod in [("slot manual nh1", SlotManual(S, C)), ("slot nogemm-softmax", SlotQKfree(S, C))]:
    mod = mod.to(dev)
    x = torch.randn(B, T, S, C, device=dev, requires_grad=True)
    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = mod(x)
        y.float().pow(2).mean().backward()
        x.grad = None
        for p in mod.parameters(): p.grad = None
    print(f"{name:22s} {timeit(step):7.2f} ms")

# also: how expensive is a bare 128->128 linear on (B,T,S,C)?
lin = nn.Linear(128, 128, bias=False).to(dev)
x = torch.randn(B, T, S, C, device=dev, requires_grad=True)
def step2():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = lin(x)
    y.float().pow(2).mean().backward(); x.grad=None; lin.weight.grad=None
print(f"{'bare 128->128 linear':22s} {timeit(step2):7.2f} ms")

# and the MLP floor
mlp = nn.Sequential(nn.Linear(512,2048,bias=False), nn.GELU(), nn.Linear(2048,512,bias=False)).to(dev)
x2 = torch.randn(B, T, 512, device=dev, requires_grad=True)
def step3():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = mlp(x2)
    y.float().pow(2).mean().backward(); x2.grad=None
    for p in mlp.parameters(): p.grad=None
print(f"{'MLP 512-2048-512':22s} {timeit(step3):7.2f} ms")

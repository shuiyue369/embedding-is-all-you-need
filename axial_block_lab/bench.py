import time, torch, torch.nn.functional as F
from model import GPT
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"

def build(arch, share, slotmlp, hid):
    m = GPT(65, 256, 512, 4, 4, arch=arch, mlp_hidden=hid, n_slot=4,
            share_slot=share, slot_mlp=slotmlp).to(dev)
    return m

def bench(m, name, B=32, T=256, iters=20):
    x = torch.randint(0, 65, (B, T), device=dev)
    y = torch.randint(0, 65, (B, T), device=dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    for i in range(5):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, l = m(x, y)
        l.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); t0 = time.time()
    for i in range(iters):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, l = m(x, y)
        l.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / iters
    tok = B * T
    fl = 6 * m.n_params * tok
    print(f"{name:14s} {dt*1e3:7.1f} ms/step  {tok/dt/1e3:6.1f} ktok/s  "
          f"eff {fl/dt/1e12:5.2f} TFLOP/s  params {m.n_params/1e6:.2f}M")

ms = {
 "std":          build("std", False, False, 2048),
 "axial_split":  build("axial", False, False, 2048),
 "axial_shared": build("axial", True, False, 2048),
 "axial_lean":   build("axial", True, True, 512),
}
for k, m in ms.items():
    bench(m, k)

print("\n--- profiler: axial_shared ---")
m = ms["axial_shared"]
x = torch.randint(0, 65, (32, 256), device=dev); y = torch.randint(0, 65, (32, 256), device=dev)
for _ in range(3):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, l = m(x, y)
    l.backward()
torch.cuda.synchronize()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(10):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, l = m(x, y)
        l.backward()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=18))

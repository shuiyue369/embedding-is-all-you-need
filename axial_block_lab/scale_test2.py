"""Is the slow-down an artifact of small blocks?  Sweep S (block count) and d (width)."""
import time, torch
from model import GPT
torch.set_float32_matmul_precision("high"); torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"
B, T = 32, 256
TOK = B * T

def bench(m, iters=12, warm=4):
    x = torch.randint(0, 65, (B, T), device=dev)
    y = torch.randint(0, 65, (B, T), device=dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    for _ in range(warm):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, l = m(x, y)
        l.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(iters):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, l = m(x, y)
        l.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / iters
    return dt * 1e3, 6 * m.n_params * TOK / dt / 1e12

print("== fixed d=512, vary block count S (C = 512/S) ==")
print(f"{'variant':16s} {'C':>5s} {'params':>8s} {'ms/step':>9s} {'TFLOP/s':>9s} {'vs std':>7s}")
res = {}
for name, kw in [("std (S=1, 512w)", None), ("axial S=1", dict(arch="axial", n_slot=1, share_slot=True)),
                 ("axial S=2", dict(arch="axial", n_slot=2, share_slot=True)),
                 ("axial S=4", dict(arch="axial", n_slot=4, share_slot=True))]:
    m = GPT(65, T, 512, 4, 4, mlp_hidden=2048, **(kw or {})).to(dev)
    ms, tf = bench(m)
    res[name] = ms
    C = 512 if (kw is None or kw["n_slot"] == 1) else 512 // kw["n_slot"]
    print(f"{name:16s} {C:5d} {m.n_params/1e6:8.2f} {ms:9.1f} {tf:9.2f} "
          f"{ms/res['std (S=1, 512w)']:7.2f}")
    del m; torch.cuda.empty_cache()

print("\n== fixed S=4, vary width d (C = d/4) ==")
print(f"{'d':>6s} {'C':>5s} {'std ms':>8s} {'axial ms':>9s} {'ratio':>7s} {'std TF':>7s} {'ax TF':>7s}")
for d in (256, 384, 512, 768, 1024):
    try:
        a = GPT(65, T, d, 4, 4, mlp_hidden=4 * d).to(dev)
        ma, tfa = bench(a)
        del a; torch.cuda.empty_cache()
        b = GPT(65, T, d, 4, 4, arch="axial", n_slot=4, share_slot=True,
                mlp_hidden=4 * d).to(dev)
        mb, tfb = bench(b)
        del b; torch.cuda.empty_cache()
        print(f"{d:6d} {d//4:5d} {ma:8.1f} {mb:9.1f} {mb/ma:7.2f} {tfa:7.2f} {tfb:7.2f}")
    except RuntimeError as e:
        print(f"{d:6d} OOM/fail: {str(e)[:70]}")
        torch.cuda.empty_cache()

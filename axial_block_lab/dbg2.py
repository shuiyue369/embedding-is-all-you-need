"""Small-scale ablation: why does the axial model stall?  (does NOT touch model.py)"""
import math, types, torch
import torch.nn as nn, torch.nn.functional as F
from model import GPT
from data import load_tiny_shakespeare

torch.set_float32_matmul_precision("high"); torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"
ROOT = r"C:\Users\34318\Desktop\embedding is all you need"
tr, va, chars, stoi = load_tiny_shakespeare(ROOT + r"\input.txt")
T, B, STEPS, LR = 128, 16, 400, 6e-4
D, L, H, S = 256, 2, 4, 4

def make(kind):
    arch = "std" if kind == "std" else "axial"
    m = GPT(65, T, D, L, H, arch=arch, mlp_hidden=4 * D, n_slot=S, share_slot=True).to(dev)
    if kind == "noslot":
        def f(self, x):
            Bb, Tt, S_, C = x.shape
            x = x + self.ctx_attn(self.ln2(x))
            f_ = self.ln3(x.reshape(Bb, Tt, S_ * C))
            return x + self.mlp(f_).reshape(Bb, Tt, S_, C)
        for b in m.blocks: b.forward = types.MethodType(f, b)
    elif kind == "flatln":
        for b in m.blocks:
            b.ln1 = nn.LayerNorm(D).to(dev)
            b.ln2 = nn.LayerNorm(D).to(dev)
            def f(self, x, _ln1=b.ln1, _ln2=b.ln2):
                Bb, Tt, S_, C = x.shape
                h1 = _ln1(x.reshape(Bb, Tt, S_ * C)).reshape(Bb, Tt, S_, C)
                x = x + self.slot_attn(h1)
                h2 = _ln2(x.reshape(Bb, Tt, S_ * C)).reshape(Bb, Tt, S_, C)
                x = x + self.ctx_attn(h2)
                f_ = self.ln3(x.reshape(Bb, Tt, S_ * C))
                return x + self.mlp(f_).reshape(Bb, Tt, S_, C)
            b.forward = types.MethodType(f, b)
    elif kind == "kaiming":
        with torch.no_grad():
            for b in m.blocks:
                b.ctx_attn.w_qkv.normal_(0, 1.0 / math.sqrt(128))
                b.ctx_attn.w_out.normal_(0, 1.0 / math.sqrt(128))
    return m

@torch.no_grad()
def val_loss(m, nbatch=8):
    m.eval(); tot = 0.0
    for i in range(nbatch):
        j = i * T * 37 % (len(va) - T - 1)
        x = va[j:j + T][None].to(dev); y = va[j + 1:j + 1 + T][None].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, l = m(x, y)
        tot += l.item()
    m.train(); return tot / nbatch

for kind in ("std", "axial", "noslot", "flatln", "kaiming"):
    torch.manual_seed(0)
    m = make(kind)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator().manual_seed(0)
    log = []
    for step in range(1, STEPS + 1):
        ix = torch.randint(len(tr) - T - 1, (B,), generator=g)
        x = torch.stack([tr[i:i + T] for i in ix]).to(dev)
        y = torch.stack([tr[i + 1:i + 1 + T] for i in ix]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, l = m(x, y)
        opt.zero_grad(set_to_none=True); l.backward(); opt.step()
        if step % 100 == 0:
            log.append(f"{step}:{val_loss(m):.3f}")
    print(f"{kind:8s} params={m.n_params/1e6:5.2f}M  val " + "  ".join(log), flush=True)

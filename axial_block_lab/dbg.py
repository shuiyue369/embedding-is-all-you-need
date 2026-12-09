"""Can the axial model even overfit one fixed batch?  (bug detector)"""
import types, torch, torch.nn.functional as F
from model import GPT
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"
B, T = 8, 128
torch.manual_seed(0)
x = torch.randint(0, 65, (B, T), device=dev)
y = torch.randint(0, 65, (B, T), device=dev)

def build(kind):
    m = GPT(65, T, 512, 4, 4, arch="std" if kind == "std" else "axial",
            mlp_hidden=2048, n_slot=4, share_slot=True).to(dev)
    if kind == "noslot":
        def fwd(self, x):
            Bb, Tt, S, C = x.shape
            x = x + self.ctx_attn(self.ln2(x))
            f = self.ln3(x.reshape(Bb, Tt, S * C))
            return x + self.mlp(f).reshape(Bb, Tt, S, C)
        for b in m.blocks:
            b.forward = types.MethodType(fwd, b)
    return m

for kind in ("std", "axial", "noslot"):
    m = build(kind)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    hist = []
    for i in range(1, 401):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, l = m(x, y)
        opt.zero_grad(set_to_none=True)
        l.backward(); opt.step()
        if i % 100 == 0:
            hist.append(f"{i}:{l.item():.3f}")
    print(f"{kind:8s} " + "  ".join(hist))

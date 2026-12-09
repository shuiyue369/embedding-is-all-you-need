import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/mm26/code")
from mm26_sparsewidth import SparseWidthLM

ck = torch.load("/root/mm26/runs/sparse_s101_latest.pt", map_location="cpu", weights_only=False)
m = SparseWidthLM(vocab=6400, d=512, n_stream=4, n_blocks=8, n_heads=8,
                  n_kv=2, hd=64, inter=1408, token_attn=True)
m.load_state_dict(ck["model"])
print("checkpoint", ck["step"], "params", m.n_params(), flush=True)
print("gates", [round(b.intra_gate.item(), 6) for b in m.blocks], flush=True)
print("final RMS gain mean/stream", [round(x, 5) for x in m.nf.g.mean(-1).tolist()], flush=True)
print("final RMS gain std/stream", [round(x, 5) for x in m.nf.g.std(-1).tolist()], flush=True)


def offdiag_cos(w):
    z = w.float().flatten(1)
    z = F.normalize(z, dim=-1)
    c = z @ z.t()
    n = len(z)
    return ((c.sum() - c.trace()) / (n * (n - 1))).item()


print("=== cross-stream weight cosine: zero means unrelated, near one means redundant ===", flush=True)
for layer, b in enumerate(m.blocks):
    vals = {}
    for kind in ("wq", "wk", "wv", "wo"):
        w = torch.stack([p.weight for p in getattr(b, kind)])
        vals[kind] = offdiag_cos(w)
    print("layer", layer, {k: round(v, 4) for k, v in vals.items()}, flush=True)

e = m.tok.weight.view(6400, 4, 512)
print("embedding cross-stream cosine", round(offdiag_cos(e.permute(1, 0, 2).reshape(4, -1)), 4),
      "(this one compares whole table slices)", flush=True)

va = np.load("/root/mm26/data/docs_mini_val.npy")
ids = torch.as_tensor(np.asarray(va[:4]), dtype=torch.long).cuda()
m.cuda().eval()
records = []
hooks = []


def make_hook(layer):
    def hook(module, args, out):
        x = out.detach().float()
        pairs = [F.cosine_similarity(x[:, i], x[:, j], dim=-1).mean().item()
                 for i in range(4) for j in range(i + 1, 4)]
        rms = x.pow(2).mean(dim=(0, 2, 3)).sqrt().cpu().tolist()
        records.append((layer, sum(pairs) / len(pairs), rms))
    return hook


for layer, b in enumerate(m.blocks):
    hooks.append(b.register_forward_hook(make_hook(layer)))
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    m(ids[:, :-1])
for h in hooks:
    h.remove()
print("=== block-output cross-stream activation cosine and RMS ===", flush=True)
for layer, cos, rms in records:
    print("layer", layer, "cos", round(cos, 4), "rms", [round(x, 4) for x in rms], flush=True)

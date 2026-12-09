import math
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/mm26/code")
from mm26_sparsewidth import SparseWidthLM

CKPT = "/root/mm26/runs/sparse_s101_diag_snapshot.pt"
DATA = "/root/mm26/data"
DEV = "cuda"


def rms(x):
    return x.float().pow(2).mean().sqrt().item()


def vector_rms(x, dims):
    return x.float().pow(2).mean(dim=dims).sqrt().cpu().tolist()


def fmt(xs):
    return "[" + ", ".join(f"{float(x):.4g}" for x in xs) + "]"


print("=== checkpoint ===", flush=True)
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
model = SparseWidthLM(vocab=6400, d=512, n_stream=4, n_blocks=8, n_heads=8,
                      n_kv=2, hd=64, inter=1408, token_attn=True)
model.load_state_dict(ck["model"])
print("step", ck["step"], "params", model.n_params(), "logit_scale", model.logit_scale)
print("optimizer", {k: v for k, v in ck["opt"]["param_groups"][0].items() if k != "params"})

print("=== weight movement from exact seed-101 initialization ===", flush=True)
torch.manual_seed(101)
fresh = SparseWidthLM(vocab=6400, d=512, n_stream=4, n_blocks=8, n_heads=8,
                      n_kv=2, hd=64, inter=1408, token_attn=True)
with torch.no_grad():
    e = model.tok.weight.view(6400, 4, 512)
    e0 = fresh.tok.weight.view(6400, 4, 512)
    print("embedding RMS/stream", fmt(vector_rms(e, (0, 2))))
    print("embedding relative drift/stream", fmt([
        ((e[:, s] - e0[:, s]).norm() / e0[:, s].norm()).item() for s in range(4)]))
    for layer, (b, b0) in enumerate(zip(model.blocks, fresh.blocks)):
        parts = []
        for kind in ("wq", "wk", "wv", "gate_proj", "up_proj"):
            if kind in ("gate_proj", "up_proj"):
                p, p0 = getattr(b, kind).weight, getattr(b0, kind).weight
                rel = ((p - p0).norm() / p0.norm()).item()
                parts.append(f"{kind}:rel={rel:.3f},rms={rms(p):.4f}")
            else:
                ps, ps0 = getattr(b, kind), getattr(b0, kind)
                w = torch.stack([p.weight for p in ps])
                w0 = torch.stack([p.weight for p in ps0])
                rel = ((w - w0).norm() / w0.norm()).item()
                parts.append(f"{kind}:rel={rel:.3f},stream_rms={fmt(vector_rms(w, (1, 2)))}")
        print(f"L{layer} " + " | ".join(parts))
        print(f"L{layer} wo stream_rms={fmt(vector_rms(torch.stack([p.weight for p in b.wo]), (1, 2)))} "
              f"down_rms={rms(b.down_proj.weight):.4f} intra_gate={b.intra_gate.item():+.6f}")

print("=== optimizer state for token-internal gates ===", flush=True)
names = [n for n, _ in model.named_parameters()]
name_to_index = {n: i for i, n in enumerate(names)}
for layer in range(8):
    idx = name_to_index[f"blocks.{layer}.intra_gate"]
    st = ck["opt"]["state"].get(idx, {})
    av = st.get("exp_avg")
    sq = st.get("exp_avg_sq")
    print(layer, "value", model.blocks[layer].intra_gate.item(),
          "exp_avg", None if av is None else av.item(),
          "sqrt_v", None if sq is None else sq.sqrt().item(),
          "opt_step", None if "step" not in st else float(st["step"]))

print("=== one-microbatch gradient diagnostic (no optimizer step) ===", flush=True)
model.to(DEV)
model.train()
model.zero_grad(set_to_none=True)
tr = np.load(os.path.join(DATA, "docs_mini.npy"), mmap_mode="r")
step = int(ck["step"])
order = np.random.default_rng(np.random.SeedSequence([101, 1, (step // 4954)])).permutation(len(tr))
lo = (step % 4954) * 256
docs = order[lo:lo + 256]
ids = torch.as_tensor(np.asarray(tr[docs[:8]]), dtype=torch.long).to(DEV)
lab = ids.clone()
lab[ids == 0] = -100
with torch.autocast("cuda", dtype=torch.bfloat16):
    out = model(ids[:, :-1])
loss = F.cross_entropy(out.reshape(-1, out.size(-1)).float(), lab[:, 1:].reshape(-1), ignore_index=-100)
loss.backward()
print("micro loss", loss.item(), "global grad norm", math.sqrt(sum(
    p.grad.float().pow(2).sum().item() for p in model.parameters() if p.grad is not None)))
for layer, b in enumerate(model.blocks):
    msg = [f"L{layer}"]
    for kind in ("wq", "wk", "wv", "wo"):
        vals = []
        for p in getattr(b, kind):
            grad = p.weight.grad
            vals.append(0.0 if grad is None else grad.float().norm().item())
        msg.append(f"g_{kind}={fmt(vals)}")
    for kind in ("gate_proj", "up_proj", "down_proj"):
        grad = getattr(b, kind).weight.grad
        msg.append(f"g_{kind}={0.0 if grad is None else grad.float().norm().item():.4g}")
    msg.append(f"gate={b.intra_gate.item():+.5f}")
    msg.append(f"g_intra={0.0 if b.intra_gate.grad is None else b.intra_gate.grad.item():+.6g}")
    print(" | ".join(msg), flush=True)
model.zero_grad(set_to_none=True)
model.eval()

print("=== forward activation and attention diagnostic ===", flush=True)
va = np.load(os.path.join(DATA, "docs_mini_val.npy"))
ids = torch.as_tensor(np.asarray(va[:4]), dtype=torch.long).to(DEV)


def inspect_block(b, x, layer):
    B, S, T, d = x.shape
    H, G, hd = b.H, b.G, b.hd
    x_in = x
    h = b.n1(x)
    wq = torch.stack([m.weight for m in b.wq])
    wk = torch.stack([m.weight for m in b.wk])
    wv = torch.stack([m.weight for m in b.wv])
    q = torch.einsum("bstd,sed->bste", h, wq).view(B, S, T, H, hd)
    k = torch.einsum("bstd,sed->bste", h, wk).view(B, S, T, G, hd)
    v = torch.einsum("bstd,sed->bste", h, wv).view(B, S, T, G, hd)
    cos, sin = __import__("smallmodel").rope_tables(T, hd, x.device, q.dtype)
    q = __import__("smallmodel").apply_rope(q.permute(0, 2, 1, 3, 4), cos, sin, T).permute(0, 2, 1, 3, 4)
    k = __import__("smallmodel").apply_rope(k.permute(0, 2, 1, 3, 4), cos, sin, T).permute(0, 2, 1, 3, 4)
    k = k.index_select(3, b.kv_idx)
    v = v.index_select(3, b.kv_idx)
    qt = q.permute(0, 1, 3, 2, 4).reshape(B * S, H, T, hd)
    kt = k.permute(0, 1, 3, 2, 4).reshape(B * S, H, T, hd)
    vt = v.permute(0, 1, 3, 2, 4).reshape(B * S, H, T, hd)
    ot4 = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, scale=hd ** -0.5)
    ot = ot4.view(B, S, H, T, hd).permute(0, 1, 3, 2, 4)
    qs = q.permute(0, 2, 3, 1, 4).reshape(B * T * H, S, hd)
    ks = k.permute(0, 2, 3, 1, 4).reshape(B * T * H, S, hd)
    vs = v.permute(0, 2, 3, 1, 4).reshape(B * T * H, S, hd)
    os4 = F.scaled_dot_product_attention(qs.unsqueeze(1), ks.unsqueeze(1), vs.unsqueeze(1),
                                         is_causal=False, scale=hd ** -0.5).squeeze(1)
    os_ = os4.view(B, T, H, S, hd).permute(0, 3, 1, 2, 4)
    wo = torch.stack([m.weight for m in b.wo])
    dt = torch.einsum("bstd,sed->bste", ot.reshape(B, S, T, d), wo)
    di_raw = torch.einsum("bstd,sed->bste", os_.reshape(B, S, T, d), wo)
    x_mid = x + dt + b.intra_gate * di_raw
    y = b.n2(x_mid)
    mlp = b.down_proj(F.silu(b.gate_proj(y)) * b.up_proj(y))
    x_out = x_mid + mlp

    qtime = q.permute(0, 1, 3, 2, 4)
    ktime = k.permute(0, 1, 3, 2, 4)
    qpos = torch.tensor([1, 3, 7, 15, 31, 63, 127, 199, T - 1], device=x.device)
    qpos = qpos[qpos < T]
    qsample = qtime.index_select(3, qpos)
    scores = (qsample @ ktime.transpose(-1, -2)).float() * (hd ** -0.5)
    mask = torch.arange(T, device=x.device)[None, :] > qpos[:, None]
    scores = scores.masked_fill(mask[None, None, None], float("-inf"))
    p = scores.softmax(-1)
    ent = -(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum(-1)
    norm_ent = ent / torch.log(qpos.float() + 1).view(1, 1, 1, -1).clamp_min(1e-6)
    gather_idx = qpos.view(1, 1, 1, -1, 1).expand(B, S, H, -1, 1)
    self_attn = p.gather(-1, gather_idx).mean()

    qi = q.permute(0, 2, 3, 1, 4)
    ki = k.permute(0, 2, 3, 1, 4)
    si = (qi @ ki.transpose(-1, -2)).float() * (hd ** -0.5)
    pi = si.softmax(-1)
    offdiag = (1 - pi.diagonal(dim1=-2, dim2=-1).mean(-1)).mean()
    enti = -(pi.clamp_min(1e-12) * pi.clamp_min(1e-12).log()).sum(-1).mean() / math.log(S)
    print(f"L{layer} in_rms={rms(x_in):.4f} out_rms={rms(x_out):.4f} "
          f"out_stream_rms={fmt(vector_rms(x_out, (0, 2, 3)))}")
    print(f"   time_ent={norm_ent.mean().item():.3f} time_self={self_attn.item():.3f} "
          f"intra_ent={enti.item():.3f} intra_offdiag={offdiag.item():.3f} gate={b.intra_gate.item():+.5f}")
    print(f"   attn_rms={rms(dt):.4f} gated_intra/attn={rms(b.intra_gate * di_raw) / max(rms(dt), 1e-12):.4f} "
          f"mlp_rms={rms(mlp):.4f} update/in={rms(x_out - x_in) / max(rms(x_in), 1e-12):.4f}")
    return x_out


seq_len = ids.shape[1] - 1
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    x = model.tok(ids[:, :-1]).view(4, seq_len, 4, 512).permute(0, 2, 1, 3)
    print("embedding activation rms", rms(x), "per stream", fmt(vector_rms(x, (0, 2, 3))))
    for layer, b in enumerate(model.blocks):
        x = inspect_block(b, x, layer)
    flat = model.nf(x).permute(0, 2, 1, 3).reshape(4, seq_len, 2048)
    logits = torch.einsum("btd,vd->btv", flat, model.tok.weight) * model.logit_scale

print("=== validation loss by position (32 documents) ===", flush=True)
ce_pos = torch.zeros(seq_len, device=DEV)
n_pos = torch.zeros(seq_len, device=DEV)
ce_sum = 0.0
n_total = 0
self_sum = 0.0
logit_sq = 0.0
logit_n = 0
with torch.no_grad():
    for start in range(0, 32, 8):
        batch = torch.as_tensor(np.asarray(va[start:start + 8]), dtype=torch.long).to(DEV)
        labels = batch[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(batch[:, :-1])
        o = o.float()
        valid = labels != 0
        losses = F.cross_entropy(o.reshape(-1, 6400), labels.reshape(-1), ignore_index=0, reduction="none").view(labels.shape)
        ce_pos += (losses * valid).sum(0)
        n_pos += valid.sum(0)
        ce_sum += (losses * valid).sum().item()
        n_total += valid.sum().item()
        self_logits = o.gather(-1, batch[:, :-1].unsqueeze(-1))
        self_sum += self_logits[valid].sum().item()
        logit_sq += o[valid].pow(2).sum().item()
        logit_n += valid.sum().item() * 6400
print("subset CE", ce_sum / n_total, "mean input-token logit", self_sum / n_total,
      "logit RMS", math.sqrt(logit_sq / logit_n))
for a, b in ((0, 16), (16, 32), (32, 64), (64, 128), (128, 240), (240, seq_len)):
    if a >= seq_len:
        continue
    b = min(b, seq_len)
    print(f"position {a:3d}-{b - 1:3d}: CE={(ce_pos[a:b].sum() / n_pos[a:b].sum()).item():.4f}, n={int(n_pos[a:b].sum())}")

# -*- coding: utf-8 -*-
"""快速探针：把 SiLU 换成「SiLU + 可学习形变」，只训练激活参数，基座冻结。

形变形式（全部 0 初始化 => 第 0 步逐位等于原模型）：
    a(x) = SiLU(x) + s*x + b + sum_k [ A_k*sin(w_k*x) + B_k*cos(w_k*x) ]
    w_k = w0 * 2^k    （几何频率，不学）

变体：
    silu     不训练（基线，只评测）
    affine   只有 s,b（对照：证明增益不是单纯的尺度/平移）
    sine     每层一套 (s,b,A,B)，共享给该层全部通道
    psine    每个通道一套（1408 套/层）

用法：
    python act_probe.py --mode bench
    python act_probe.py --variant sine --w0 1.0 --steps 300 --out ../results/act_probe.jsonl
"""
import argparse, json, math, os, sys, time, types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from smallmodel import SmallLM
from official_train import eval_docs, PAD, IGN, VOCAB

USE_CKPT = os.environ.get("ACT_CKPT", "1") == "1"

ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")


class SineAct(nn.Module):
    def __init__(self, width, nharm=4, w0=1.0, per_channel=True, base="silu"):
        super().__init__()
        self.base = base
        n = width if per_channel else 1
        self.nharm, self.per_channel = nharm, per_channel
        self.s = nn.Parameter(torch.zeros(n))
        self.b = nn.Parameter(torch.zeros(n))
        self.A = nn.Parameter(torch.zeros(n, nharm))
        self.B = nn.Parameter(torch.zeros(n, nharm))
        self.register_buffer("w", torch.tensor([w0 * 2 ** k for k in range(nharm)], dtype=torch.float32))

    def forward(self, x):
        # 显存：sin/cos 各是一份 (B,L,r,W,nharm) fp32，8 层叠起来直接 OOM。
        # 训练时用重算（checkpoint），只保留 x。
        if USE_CKPT and self.training and torch.is_grad_enabled():
            return checkpoint(self._f, x, use_reentrant=False)
        return self._f(x)

    def _f(self, x):
        dt = x.dtype
        xf = x.float()
        z = xf.unsqueeze(-1) * self.w.view(1, 1, 1, 1, -1)
        Av = self.A.view(1, 1, 1, self.A.shape[0], self.nharm)
        Bv = self.B.view(1, 1, 1, self.B.shape[0], self.nharm)
        corr = (torch.sin(z) * Av + torch.cos(z) * Bv).sum(-1)
        b0 = F.silu(xf) if self.base == "silu" else torch.tanh(xf)
        out = b0 + self.s * xf + self.b + corr
        return out.to(dt)

    def state(self):
        return {"s": self.s.detach().float().cpu().tolist(),
                "b": self.b.detach().float().cpu().tolist(),
                "A": self.A.detach().float().cpu().tolist(),
                "B": self.B.detach().float().cpu().tolist(),
                "w": self.w.tolist(), "per_channel": self.per_channel}


def _mlp_with(self, x, _act):
    h = self.n2(x)
    y = torch.einsum("btjd,ijd->btid", h, self.B)
    if self.mlp_bias:
        g = _act(self.gate_proj(y) + self.bg) * (self.up_proj(y) + self.bu)
        return self.down_proj(g) + self.bd
    g = _act(self.gate_proj(y)) * self.up_proj(y)
    return self.down_proj(g)


def attach(m, variant, nharm, w0, base="silu"):
    if variant == "silu" and base == "silu":
        return 0
    per_channel = (variant == "psine")
    n_par = 0
    for blk in m.blocks:
        act = SineAct(1408, nharm=nharm, w0=w0, per_channel=per_channel, base=base).to(next(m.parameters()).device)
        blk.act = act
        if variant == "affine":
            act.A.requires_grad_(False)
            act.B.requires_grad_(False)
        n_par += sum(p.numel() for p in act.parameters() if p.requires_grad)
        blk.mlp = types.MethodType(lambda self, x, _a=act: _mlp_with(self, x, _a), blk)
    return n_par


def build(variant, nharm, w0, dev, base="silu"):
    m = SmallLM(VOCAB, d=512, r=1, n_blocks=8, n_heads=8, n_kv=2, hd=64,
                inter=1408, readout="res", mlp_bias=True).to(dev)
    ck = torch.load(os.path.join(ROOT, "ckpt", "r1_aligned.pt"), map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    n = attach(m, variant, nharm, w0, base)
    return m, n, ck.get("opt_step")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="run", choices=["bench", "run"])
    ap.add_argument("--variant", default="sine", choices=["silu", "affine", "sine", "psine"])
    ap.add_argument("--nharm", type=int, default=4)
    ap.add_argument("--w0", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    ap.add_argument("--train-file", default="docs_mini.npy")
    ap.add_argument("--val-file", default="docs_mini_val.npy")
    ap.add_argument("--base-act", default="silu", choices=["silu", "tanh"],
                    help="起始激活；tanh = 故意换错，看正弦+线性项能否把它拉回 SiLU")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tr = np.load(os.path.join(DATA, args.train_file), mmap_mode="r")
    va = np.load(os.path.join(DATA, args.val_file))
    L = tr.shape[1]

    m, n_par, step0 = build(args.variant, args.nharm, args.w0, dev, args.base_act)
    params = [p for p in m.parameters() if p.requires_grad]

    if args.mode == "bench":
        if not params:
            m.row_emb.requires_grad_(True)
            params = [m.row_emb]
        m.train()
        opt = torch.optim.AdamW(params or [m.row_emb], lr=args.lr, fused=(dev == "cuda"))
        ids = torch.as_tensor(np.asarray(tr[:args.batch]), dtype=torch.long).to(dev)
        lab = ids.clone(); lab[ids == PAD] = IGN
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(ids[:, :-1])
                l = F.cross_entropy(o.reshape(-1, VOCAB).float(), lab[:, 1:].reshape(-1), ignore_index=IGN)
            l.backward()
        torch.cuda.synchronize(); t0 = time.time(); n = 5
        for _ in range(n):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(ids[:, :-1])
                l = F.cross_entropy(o.reshape(-1, VOCAB).float(), lab[:, 1:].reshape(-1), ignore_index=IGN)
            l.backward(); opt.step()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / n
        print("variant=%s B=%d  %.3f s/step  %.0f tok/s  peak %.2f GB  trainable=%d"
              % (args.variant, args.batch, dt, args.batch * (L - 1) / dt,
                 torch.cuda.max_memory_allocated() / 2 ** 30, n_par), flush=True)
        return

    opt = torch.optim.AdamW(params, lr=args.lr, fused=(dev == "cuda"))
    base_loss = eval_docs(m, va, dev)[0]
    print("tag=%s variant=%s w0=%.2f nharm=%d trainable=%d | step0 val %.4f ppl %.2f"
          % (args.tag, args.variant, args.w0, args.nharm, n_par, base_loss, math.exp(base_loss)), flush=True)
    if args.variant == "silu":
        print("RESULT tag=%s variant=silu steps=0 val=%.4f ppl=%.3f" % (args.tag, base_loss, math.exp(base_loss)), flush=True)
        return
    rec = {"tag": args.tag, "variant": args.variant, "w0": args.w0, "nharm": args.nharm,
           "trainable": n_par, "base_step": step0, "step0_val": base_loss, "evals": []}

    m.train()
    t0 = time.time()
    seen = 0
    rng = np.random.default_rng(args.seed)
    for st in range(1, args.steps + 1):
        idx = rng.integers(0, len(tr), args.batch)
        ids = torch.as_tensor(np.asarray(tr[idx]), dtype=torch.long).to(dev)
        lab = ids.clone(); lab[ids == PAD] = IGN
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(ids[:, :-1])
            loss = F.cross_entropy(o.reshape(-1, VOCAB).float(), lab[:, 1:].reshape(-1), ignore_index=IGN)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        seen += args.batch * (L - 1)
        if args.eval_every and st % args.eval_every == 0:
            vl = eval_docs(m, va, dev)[0]
            rec["evals"].append([st, seen, vl])
            print("  step %4d  %6.1fM tok  val %.4f  (%.1fs)" % (st, seen / 1e6, vl, time.time() - t0), flush=True)
            m.train()
    vl = eval_docs(m, va, dev)[0]
    rec.update({"steps": args.steps, "tokens": seen, "val": vl, "ppl": math.exp(vl),
                "delta": vl - base_loss, "secs": time.time() - t0})
    if args.variant != "silu":
        rec["acts"] = [blk.act.state() for blk in m.blocks]
        rec["max_abs_corr"] = [float(max(abs(v) for v in blk.act.A.detach().flatten().tolist() + blk.act.B.detach().flatten().tolist())) for blk in m.blocks]
    print("RESULT tag=%s variant=%s w0=%.2f steps=%d tok=%.1fM val=%.4f ppl=%.3f delta=%+0.4f (%.1fs)"
          % (args.tag, args.variant, args.w0, args.steps, seen / 1e6, vl, math.exp(vl),
             vl - base_loss, time.time() - t0), flush=True)
    if args.out:
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + chr(10))


if __name__ == "__main__":
    main()

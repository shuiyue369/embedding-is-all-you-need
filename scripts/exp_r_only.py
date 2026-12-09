# -*- coding: utf-8 -*-
"""用户要求的最干净对照：**只改 r（行数），其余全部固定**

固定不动的量：
  · d（列宽 / 矩阵右乘维度）
  · 嵌入层：tok 的 emb_rank p 固定，emb_v 用固定秩的瓶颈（p -> r·d 走 p->p_out->r·d）
  · MLP：`mlp_mode=fixed`，走展平语义 fc1: r·d -> mlp_hidden, fc2: mlp_hidden -> r·d
  · 位置编码：正弦（零参数）
  · Q/K/V/O：n×n，只跟 d 有关
  · head：V×r·d 独立（不绑定，保持"输入/输出头都是固定项"）
  · block 数、norm（row）、lr、steps、数据、seed

=> 参数量对 r **完全不敏感**，r 是唯一变量。
   于是"最优 r"就是"最优语义矩阵形状"，不掺任何配平。

用法:
  python exp_r_only.py --d 64 --r-list 2,4,8,16,32,64 --seed 0
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cls_understanding import BiMatrixBlock, make_norm  # noqa
from exp_depth_collapse import load_poems, build_char_vocab, make_batches, DEV  # noqa


class ROnlyLM(nn.Module):
    """只让 r 变的矩阵语义 LM —— **参数量对 r 完全不敏感**。

    做法：把两个原本随 r 线性增长的项也钉死。
      · 输入侧 emb_v：p -> p_out -> r*d，其中第二级用**逐行共享**的 n×n 矩阵
        （每行独立做 p_out->d），所以参数量 = p_out*d，与 r 无关。
      · 输出侧 head：先把 r 行用固定向量 pool 成 d 维，再 d -> V，
        参数量 = r*d + d*V，与 r 无关（pool 向量只有 r*d 个）。
    再加上：
      · MLP 走展平 + 固定宽度（mlp_mode='fixed'）
      · 位置编码正弦（零参数）
      · Q/K/V/O 是 n×n，只跟 d 有关
    => r 是唯一变量。
    """

    def __init__(self, vocab, r, d, n_blocks=2, p=200, p_out=256,
                 mlp_hidden=256, n_heads=8, max_len=256, dropout=0.1,
                 norm="row", mlp_mode="fixed", learn_temp=False, row_attn=False):
        super().__init__()
        self.vocab, self.r, self.d = vocab, r, d
        self.n_blocks = n_blocks
        nh = n_heads if d % n_heads == 0 else 4
        self.tok = nn.Embedding(vocab, p)
        self.emb_up = nn.Linear(p, p_out, bias=False)
        # 逐行共享的 p_out -> d 投影（参数量 p_out*d，与 r 无关）
        self.emb_row = nn.Linear(p_out, d, bias=False)
        # **每行独立的偏置**：打破行间对称，让 r 行从初始化起就互不相同。
        # 只花 r*d 个参数（r=32 时 2,048），不破坏"参数量对 r 近乎恒定"。
        self.row_bias = nn.Parameter(torch.randn(r, d) * 0.02)
        # 每行独立的可学尺度（再给一点自由度，r 个参数）
        self.row_scale = nn.Parameter(torch.ones(r))
        # 正弦位置编码：零参数
        feat = r * d
        pe = torch.zeros(max_len, feat)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, feat, 2, dtype=torch.float) *
                        (-math.log(10000.0) / feat))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:pe[:, 1::2].shape[1]])
        self.register_buffer("pos", pe, persistent=False)
        self.blocks = nn.ModuleList([
            BiMatrixBlock(r, d, n_heads=nh, mlp_maps=1, qk_maps=1, norm=norm,
                          mlp="bilinear", dropout=dropout, linear="single",
                          mlp_ratio=2.0, mlp_mode=mlp_mode,
                          mlp_hidden=mlp_hidden, learn_temp=learn_temp,
                          row_attn=row_attn)
            for _ in range(n_blocks)])
        self.ln_f = make_norm(norm, r, d)
        # 输出：r 行 -> 固定 pool 向量 -> d 维 -> V
        self.out_pool = nn.Parameter(torch.randn(r) * r ** -0.5)
        self.head = nn.Linear(d, vocab, bias=False)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.emb_up.weight, std=p ** -0.5)
        nn.init.normal_(self.emb_row.weight, std=p_out ** -0.5)
        nn.init.normal_(self.head.weight, std=0.02)

    def forward(self, ids, return_layers=False):
        B, T = ids.shape
        # (B,T,p) -> (B,T,p_out) -> 沿行广播 -> (B,T,r,d)
        # emb_row 是**逐行共享**的 p_out->d 投影，参数量 p_out*d 与 r 无关；
        # 广播相当于先复制 r 份再各自投影（共享权重），但不需要物化副本。
        u = self.emb_up(self.tok(ids))                       # (B,T,p_out)
        # 与 emb_row 的权重收缩 -> (B,T,d)，再沿行展开成 (B,T,r,d)，
        # 然后加上**每行独立**的偏置与尺度 -> r 行从初始化起就不同。
        xm = torch.einsum("...i,ji->...j", u, self.emb_row.weight)
        xm = xm[..., None, :].expand(B, T, self.r, self.d)
        xm = xm * self.row_scale[None, None, :, None] + \
            self.row_bias[None, None]
        x = xm.reshape(B, T, self.r * self.d) + self.pos[:T][None]
        cm = torch.triu(torch.ones(T, T, dtype=torch.bool,
                                   device=ids.device), 1)[None].expand(B, T, T)
        xm = x.reshape(B, T, self.r, self.d)
        layers = []
        for blk in self.blocks:
            xm = blk(xm, cm)
            if return_layers:
                layers.append(xm)
        xm = self.ln_f(xm)
        pooled = torch.einsum("r,bt rd->btd", self.out_pool, xm)
        out = self.head(pooled)
        return (out, layers) if return_layers else out


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def breakdown(m):
    def n(x):
        return sum(q.numel() for q in x.parameters())
    b = m.blocks[0]
    return {"tok": m.tok.weight.numel(), "emb_up": n(m.emb_up),
            "emb_row": n(m.emb_row), "pos": 0,
            "qkvo/块": n(b.q) + n(b.k) + n(b.v) + n(b.o),
            "mlp/块": n(b.fc1) + n(b.fc2), "norm/块": n(b.ln1) + n(b.ln2),
            "out_pool": m.out_pool.numel(), "head": n(m.head),
            "TOTAL": count_params(m)}


def evaluate(model, poems, stoi, block, nb=8, batch=16):
    """返回 (平均 val_loss, token 级准确率)。准确率 = argmax 命中下一个字符的比例。"""
    model.eval()
    g = random.Random(12345)
    tot = 0.0
    correct = 0
    total = 0
    k = 0
    with torch.no_grad():
        for vx, vy in make_batches(poems, stoi, block, batch, g, nb):
            vx, vy = vx.to(DEV), vy.to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                o = model(vx)
                tot += F.cross_entropy(o.reshape(-1, model.vocab),
                                       vy.reshape(-1)).item()
            correct += (o.argmax(-1) == vy).sum().item()
            total += vy.numel()
            k += 1
    model.train()
    return tot / max(k, 1), correct / max(total, 1)


@torch.no_grad()
def post_train_diag(model, ids, n_heads=8):
    """训练后诊断：
      · 学到的每头温度 exp(τ)（若启用）—— 直接回答"模型能否自己学到放缩"
      · 行间有效项数（stable rank）—— 行是否真的分化了
      · 放缩后的注意力分数 std —— 温度是否真的把方差拉回 1
    """
    model.eval()
    B, T = ids.shape
    m, n = model.r, model.d
    nh = n // n_heads
    cm = torch.triu(torch.ones(T, T, dtype=torch.bool,
                               device=ids.device), 1)[None].expand(B, T, T)
    u = model.emb_up(model.tok(ids))
    xm = torch.einsum("...i,ji->...j", u, model.emb_row.weight)
    xm = xm[..., None, :].expand(B, T, m, n)
    xm = xm * model.row_scale[None, None, :, None] + model.row_bias[None, None]
    x = xm.reshape(B, T, m * n) + model.pos[:T][None]
    xm = x.reshape(B, T, m, n)
    taus, effs, stds = [], [], []
    for blk in model.blocks:
        h = blk._norm(blk.ln1, xm)
        hh = h.reshape(-1, m, n).float()
        hc = hh - hh.mean(dim=1, keepdim=True)
        sv = torch.linalg.svdvals(hc)
        lam = sv ** 2 / m
        eff = ((lam.sum(-1) ** 2) / (lam ** 2).sum(-1).clamp_min(1e-30)).mean()
        effs.append(eff.item())
        q, k = blk.q(h), blk.k(h)

        def split(t):
            return t.reshape(B, T, m, blk.H, blk.nh).transpose(2, 3)
        qh, kh = split(q), split(k)
        raw = torch.einsum("bthml,bshml->bhts", qh, kh)
        sc = raw / math.sqrt(m * blk.nh)
        if hasattr(blk, "tau"):          # 可学习温度已启用
            taus.append(torch.exp(blk.tau).mean().item())
            sc = sc * torch.exp(blk.tau)[None, :, None, None]
        fin = torch.isfinite(sc)
        stds.append(sc[fin].std().item())
        xm = blk(xm, cm)
    model.train()
    return {"tau_mean": (sum(taus) / len(taus)) if taus else None,
            "tau_per_block": [round(t, 4) for t in taus],
            "eff_rows": [round(e, 3) for e in effs],
            "scaled_score_std": [round(s, 3) for s in stds]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--heads", type=int, default=8,
                    help="注意力头数 H；逐行模式下总头数 = r*H")
    ap.add_argument("--r-list", default="2,4,8,16,32,64")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--p", type=int, default=200, help="tok 嵌入秩（固定）")
    ap.add_argument("--p-out", type=int, default=256, help="emb_v 瓶颈秩（固定）")
    ap.add_argument("--mlp-hidden", type=int, default=256)
    ap.add_argument("--norm", default="row")
    ap.add_argument("--temp", action="store_true",
                    help="可学习每头温度 τ（初始 0）；替代固定 1/sqrt(r*nh) 放缩")
    ap.add_argument("--row-attn", action="store_true",
                    help="逐行注意力：q/k 只在列维收缩、保留行维 r，"
                         "每行一个注意力分布（不再把 r 行压成标量）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--token-ratio", type=float, default=20.0)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--poems", type=int, default=380000)
    ap.add_argument("--vocab-max", type=int, default=2500)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    r_list = [int(x) for x in args.r_list.split(",")]
    poems = load_poems(args.poems)
    stoi, itos = build_char_vocab(poems, max_vocab=args.vocab_max)
    V = len(itos)
    val_poems, tr_poems = poems[-300:], poems[:-300]
    uniq_tok = sum(len(p) for p in tr_poems)
    torch.manual_seed(0)
    val_probe_ids = torch.randint(0, V, (8, 64)).to(DEV)
    print(f"device={DEV} poems={len(poems)} vocab={V} 唯一token={uniq_tok/1e6:.2f}M "
          f"d={args.d} blocks={args.blocks} norm={args.norm} "
          f"mlp=fixed({args.mlp_hidden}) p={args.p} seed={args.seed}", flush=True)

    results = []
    base_params = None
    for r in r_list:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        model = ROnlyLM(V, r, args.d, n_blocks=args.blocks, p=args.p,
                        p_out=args.p_out, mlp_hidden=args.mlp_hidden,
                        norm=args.norm, learn_temp=args.temp,
                        row_attn=args.row_attn, n_heads=args.heads).to(DEV)
        npar = count_params(model)
        if base_params is None:
            base_params = npar
        elif abs(npar - base_params) > 0.001 * base_params:
            print(f"    !! 警告：r={r} 参数量 {npar:,} 与基准 {base_params:,} "
                  f"偏差 >0.1%", flush=True)
        steps = min(args.max_steps, max(50, int(round(
            npar * args.token_ratio / (args.batch * args.block)))))
        tok_seen = steps * args.batch * args.block
        epochs = tok_seen / max(1, uniq_tok)
        print(f"\n=== r={r} (语义维度 {r}x{args.d}={r*args.d}) 参{npar:,} "
              f"| steps={steps} tok={tok_seen/1e6:.1f}M "
              f"({tok_seen/npar:.1f}:1) epoch={epochs:.1f}", flush=True)
        if r == r_list[0]:
            bd = breakdown(model)
            print("    参数分解: " + "  ".join(f"{k}={v:,}" for k, v in bd.items()),
                  flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                betas=(0.9, 0.95), weight_decay=0.01)
        warm = max(20, int(steps * 0.06))

        def lr_at(s):
            if s < warm:
                return args.lr * (s + 1) / warm
            q = (s - warm) / max(1, steps - warm)
            return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * q)))

        gr = random.Random(args.seed + 1)
        gen = make_batches(tr_poems, stoi, args.block, args.batch, gr, steps)
        model.train()
        t0 = time.time()
        run = 0.0
        for step, (x, y) in enumerate(gen):
            x, y = x.to(DEV), y.to(DEV)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item()
            if (step + 1) % max(1, min(200, steps // 4)) == 0:
                print(f"    step {step+1}/{steps} loss {run/(step+1):.4f} "
                      f"{time.time()-t0:.0f}s", flush=True)

        vl, vacc = evaluate(model, val_poems, stoi, args.block)
        diag = post_train_diag(model, val_probe_ids)
        res = {"r": r, "d": args.d, "sem_dim": r * args.d, "seed": args.seed,
               "norm": args.norm, "blocks": args.blocks, "p": args.p,
               "p_out": args.p_out, "mlp_hidden": args.mlp_hidden,
               "temp": args.temp,
               "params": npar, "steps": steps, "tokens_seen": tok_seen,
               "token_param_ratio": round(tok_seen / npar, 1),
               "epochs_over_data": round(epochs, 2),
               "train_loss": round(run / steps, 4), "val_loss": round(vl, 4),
               "val_acc": round(vacc, 4),
               "val_ppl": round(math.exp(min(vl, 20)), 2),
               "bits_per_char": round(vl / math.log(2), 4),
               "secs": round(time.time() - t0, 1),
               **diag}
        results.append(res)
        print(f"RESULT {json.dumps(res, ensure_ascii=False)}", flush=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
        if DEV == "cuda":
            torch.cuda.empty_cache()

    print("\n" + "=" * 92)
    print(f"只改 r 的扫描汇总  d={args.d} blocks={args.blocks} "
          f"norm={args.norm} mlp=fixed({args.mlp_hidden}) p={args.p}")
    print("=" * 92)
    print(f"{'r':>4}{'语义维度':>9}{'参数量':>11}{'tok:par':>9}"
          f"{'train':>9}{'val':>9}{'val_acc':>9}{'ppl':>8}"
          f"{'τ均值':>8}{'有效行':>8}{'放缩后std':>10}")
    for z in results:
        tau = f"{z['tau_mean']:.4f}" if z.get("tau_mean") else "-"
        print(f"{z['r']:>4}{z['sem_dim']:>9}{z['params']:>11,}"
              f"{z['token_param_ratio']:>8.1f}:1{z['train_loss']:>9.4f}"
              f"{z['val_loss']:>9.4f}{z['val_acc']*100:>8.2f}%"
              f"{z['val_ppl']:>8.2f}{tau:>8}"
              f"{z['eff_rows'][0]:>8.2f}"
              f"{z['scaled_score_std'][0]:>10.3f}")
    best = min(results, key=lambda z: z["val_loss"])
    print(f"\n最优 r = {best['r']}  (语义维度 {best['sem_dim']})  "
          f"val_acc={best['val_acc']*100:.2f}%  val_ppl={best['val_ppl']}")


if __name__ == "__main__":
    main()

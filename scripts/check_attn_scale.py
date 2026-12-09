# -*- coding: utf-8 -*-
"""诊断矩阵注意力的分数尺度：加载检查点，逐块手动前向，
验证 1/sqrt(m*nh) 放缩后分数是否落在 O(1) 区间、softmax 是否过度尖峰。"""
import math, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from cls_understanding import CLSModel, TASKS, build_vocab, encode  # noqa

CKPT = sys.argv[1] if len(sys.argv) > 1 else "ckpt_s2k_matv2.pt"

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(CKPT, map_location=dev)
if "arch" in ck:
    arch = ck["arch"]
else:  # 旧版检查点：按命令行默认补齐
    arch = {"model": "std", "heads": 4, "norm": "flat", "mlp": "bilinear",
            "emb_rank": 64, "dropout": 0.1, "max_len": 136}
print("arch:", arch)

datasets = None
loader, n_classes, is_pair = TASKS[arch.get("task", "senti")]
train_rows, val_rows, test_rows = loader()
if "vocab" in ck:
    vocab = ck["vocab"]
else:
    texts = []
    for t, _ in train_rows[:2000]:
        texts.extend(t if isinstance(t, tuple) else [t])
    vocab = build_vocab(texts)

model = CLSModel(vocab_size=len(vocab), n_classes=ck["model"]["head.weight"].shape[0],
                 model_type=arch["model"], emb_rank=arch["emb_rank"],
                 dropout=0.0, max_len=arch["max_len"], heads=arch["heads"],
                 norm=arch["norm"], mlp=arch.get("mlp", "bilinear"),
                 n_blocks=arch.get("blocks", 2),
                 shape=tuple(arch.get("shape", [32, 32])),
                 maps=arch.get("maps", 12),
                 linear=arch.get("linear", "bilinear"),
                 learn_temp=arch.get("temp", False)).to(dev)
model.load_state_dict(ck["model"])
model.eval()

datasets = None
max_len = arch["max_len"]
ids, pad_mask = encode([t for t, _ in test_rows[:64]], vocab, max_len)
ids = ids.to(dev)
pad_mask = pad_mask.to(dev)
B, T = ids.shape

with torch.no_grad():
    x = model.emb_v(model.emb_u(ids)) + \
        model.pos(torch.arange(T, device=dev))[None]
    if arch["model"] == "matrix":
        x = x.reshape(B, T, 32, 32)
    for bi, blk in enumerate(model.blocks):
        if arch["model"] == "std":
            Bx, T, d = x.shape
            h = blk.ln1(x)
            qkv = blk.qkv(h).view(Bx, T, 3, blk.H, blk.hd)
            q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))  # (B,H,T,hd)
            raw = q @ k.transpose(-2, -1)
            sc = raw / math.sqrt(blk.hd)
            sc = sc.masked_fill(pad_mask[:, None, None, :], float('-inf'))
            att = sc.softmax(dim=-1)
            mask4 = pad_mask[:, None, None, :]
            raw_v = raw.masked_fill(mask4, float("nan"))
            sc_v = sc.masked_fill(mask4, float("nan"))
            att_v = att.masked_fill(mask4, float("nan"))
            print(f"block{bi}: raw  score mean={torch.nanmean(raw_v):.3f} "
                  f"std(每行)={torch.nanmean(raw_v.std(dim=-1)):.2f} "
                  f"max={raw_v.masked_fill(mask4.expand_as(raw_v), float('-inf')).max():.1f}")
            print(f"          放缩后 mean={torch.nanmean(sc_v):.3f} "
                  f"std(每行)={torch.nanmean(sc_v.std(dim=-1)):.2f} "
                  f"max={sc_v.masked_fill(mask4.expand_as(sc_v), float('-inf')).max():.1f}")
            print(f"          softmax max-prob 均值={torch.nanmean(att_v.max(dim=-1).values):.3f} "
                  f"(均匀分布应为 {1/T:.4f})")
            per_head = torch.nanmean(sc_v.std(dim=-1), dim=(0, 2))
            print(f"          每头放缩后 std: {[round(v, 2) for v in per_head.tolist()]}")
            ctx = (att @ v).transpose(1, 2).reshape(Bx, T, d)
            x = x + blk.drop(blk.proj(ctx))
            x = x + blk.drop(blk.fc2(F.gelu(blk.fc1(blk.ln2(x)))))
            continue

        h = blk._norm(blk.ln1, x)
        q, k, v = blk.q(h), blk.k(h), blk.v(h)

        def split(t):
            return t.reshape(B, T, blk.m, blk.H, blk.nh).transpose(2, 3)

        qh, kh, vh = split(q), split(k), split(v)
        raw = torch.einsum("bthml,bshml->bhts", qh, kh)   # 未放缩
        sc = raw / math.sqrt(blk.m * blk.nh)               # 放缩后
        sc = sc.masked_fill(pad_mask[:, None, None, :], float('-inf'))
        att = sc.softmax(dim=-1)

        mask4 = pad_mask[:, None, None, :]
        raw_v = raw.masked_fill(mask4, float("nan"))
        sc_v = sc.masked_fill(mask4, float("nan"))
        att_v = att.masked_fill(mask4, float("nan"))
        print(f"block{bi}: raw  score mean={torch.nanmean(raw_v):.3f} "
              f"std(每行)={torch.nanmean(raw_v.std(dim=-1)):.2f} max={raw_v.masked_fill(mask4.expand_as(raw_v),float('-inf')).max():.1f}")
        print(f"          放缩后 mean={torch.nanmean(sc_v):.3f} "
              f"std(每行)={torch.nanmean(sc_v.std(dim=-1)):.2f} max={sc_v.masked_fill(mask4.expand_as(sc_v),float('-inf')).max():.1f}")
        print(f"          softmax max-prob 均值={torch.nanmean(att_v.max(dim=-1).values):.3f} "
              f"(均匀分布应为 {1/T:.4f})")
        per_head = torch.nanmean(sc_v.std(dim=-1), dim=(0, 2))  # (H,)
        print(f"          每头放缩后 std: {[round(v, 2) for v in per_head.tolist()]}")

        if arch["model"] == "matrix":
            ctx = torch.einsum("bhts,bshml->bthml", att, vh)
            ctx = ctx.transpose(2, 3).reshape(B, T, blk.m, blk.n)
            x = x + blk.drop(torch.einsum("mk,btkl,ln->btmn", blk.o_l, ctx, blk.o_r))
            x = x + blk.drop(blk.fc2(F.gelu(blk.fc1(blk._norm(blk.ln2, x)))))

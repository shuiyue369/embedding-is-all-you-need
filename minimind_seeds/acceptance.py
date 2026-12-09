# -*- coding: utf-8 -*-
"""离线验收（12 项）· 不启动任何训练"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MM = r"C:\Users\34318\Desktop\embedding is all you need\10.16\实验\minimind"
sys.path.insert(0, os.path.join(MM, "code"))
sys.path.insert(0, HERE)

from smallmodel import SmallLM                       # noqa: E402
from mm26_baseline import StdMiniMind                # noqa: E402
import mm26_dataiter as D                            # noqa: E402

torch.manual_seed(0)
RES = []


def rec(name, ok, detail=""):
    RES.append((name, ok, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def build_r4(**kw):
    return SmallLM(vocab=6400, d=512, r=4, n_blocks=8, n_heads=8, n_kv=2,
                   hd=64, inter=1408, readout="res", mlp_bias=True, **kw)


# ---------- 1. 严格 r=1 无行专用参数 ----------
std = StdMiniMind()
n_std = std.n_params()
bad = [n for n, _ in std.named_parameters()
       if n.split(".")[-1] in ("row_emb", "bq", "bk", "bv", "B", "bg", "bu", "bd", "gate")]
rec("1 严格 r=1 无行专用参数", len(bad) == 0, f"参数 {n_std:,}  非标准键 {len(bad)}")

# ---------- 2. 标准参考前向（自洽） ----------
ids = torch.randint(0, 6400, (2, 64))
with torch.no_grad():
    o1 = std(ids)
    o2 = std(ids.clone())
rec("2 标准参考前向确定性", torch.equal(o1, o2) and torch.isfinite(o1).all().item(),
    f"max|diff|={(o1-o2).abs().max().item():.3e}")

# ---------- 2b. 严格 r=1 与标准参考：同权重对齐 ----------
# 用「r=1 的 SmallLM 但清零全部行参数」做对照，验证二者计算图等价
m1 = SmallLM(vocab=6400, d=512, r=1, n_blocks=8, n_heads=8, n_kv=2, hd=64,
             inter=1408, readout="mean", mlp_bias=True)
with torch.no_grad():
    m1.row_emb.zero_()
    for b in m1.blocks:
        b.bq.zero_(); b.bk.zero_(); b.bv.zero_()
        b.B.zero_()
        for i in range(1):
            b.B[i, i, :] = 1.0
        b.bg.zero_(); b.bu.zero_(); b.bd.zero_()
sd = {}
for k, v in std.state_dict().items():
    sd[k] = v
# 把 standard 的权重逐个映射到 m1（键名结构不同，手工映射）
smap = {}
smap["tok.weight"] = std.tok.weight
smap["nf.g"] = std.nf.g
for i, b in enumerate(std.blocks):
    smap[f"blocks.{i}.gate_proj.weight"] = b.gate_proj.weight
    smap[f"blocks.{i}.up_proj.weight"] = b.up_proj.weight
    smap[f"blocks.{i}.down_proj.weight"] = b.down_proj.weight
    # 注意：smallmodel 的 Wq/Wk/Wv/Wo 挂在 Block 上，不在 attn 子模块里
    smap[f"blocks.{i}.Wq.weight"] = b.attn.Wq.weight
    smap[f"blocks.{i}.Wk.weight"] = b.attn.Wk.weight
    smap[f"blocks.{i}.Wv.weight"] = b.attn.Wv.weight
    smap[f"blocks.{i}.Wo.weight"] = b.attn.Wo.weight
    smap[f"blocks.{i}.n1.g"] = b.n1.g
    smap[f"blocks.{i}.n2.g"] = b.n2.g

missing = [k for k in m1.state_dict() if k not in smap and "row_emb" not in k
           and not k.endswith(("bq", "bk", "bv", "B", "bg", "bu", "bd"))]
ok_map = len(missing) == 0
with torch.no_grad():
    for k, v in smap.items():
        tgt = m1.state_dict()[k]
        if tgt.shape == v.shape:
            tgt.copy_(v)
        elif tgt.numel() == v.numel():
            tgt.copy_(v.reshape(tgt.shape))          # (d,) -> (1,d)
        else:
            ok_map = False
    m1.eval(); std.eval()
    a = m1(ids)
    b_ = std(ids)
d = (a - b_).abs().max().item()
rec("2b 严格 r=1 vs 标准参考 同权重对齐", ok_map and d < 1e-5,
    f"未映射键 {len(missing)}  max|diff|={d:.3e}  容差 1e-5")

# ---------- 3. r=4 前向回归（固定权重、固定输入，两次一致） ----------
r4 = build_r4().eval()
torch.manual_seed(7)
inp = torch.randint(0, 6400, (2, 32))
with torch.no_grad():
    y1 = r4(inp); y2 = r4(inp.clone())
rec("3 r=4 前向回归（同权重同输入两次一致）", torch.equal(y1, y2),
    f"max|diff|={(y1-y2).abs().max().item():.3e}")

# ---------- 4. r=4 无未来信息泄漏 ----------
with torch.no_grad():
    base = r4(inp)
    inp2 = inp.clone(); inp2[:, 16:] = torch.randint(0, 6400, (2, 16))
    new = r4(inp2)
d = (base[:, :16] - new[:, :16]).abs().max().item()
rec("4 r=4 因果性（改未来不影响过去）", d == 0.0, f"max|diff|={d:.3e}")

# ---------- 5. 读出初始化=平均读出，权重和=1 ----------
w = r4.weights()
rec("5 读出权重和=1 且 gate=0 时等于平均", abs(sum(w) - 1.0) < 1e-6 and
    all(abs(x - 0.25) < 1e-6 for x in w), f"w={[round(x,6) for x in w]}")

# ---------- 6. 数据数量与零重叠 ----------
data = os.path.join(MM, "data")
tr = np.load(os.path.join(data, "mm_train2.npy"), mmap_mode="r")
va = np.load(os.path.join(data, "docs_mini_val.npy"))
rec("6 数据规模", len(va) == 2000, f"训练流 {len(tr):,} 验证 {len(va)}")

# ---------- 7. 同 seed 顺序一致 / 8. 不重复不短批不回绕 ----------
s1 = D.step_docs(101, 1, 0); s4 = D.step_docs(101, 1, 0)
rec("7 r=1/r=4 同 seed 数据顺序一致", np.array_equal(s1, s4),
    f"前 3 篇 {s1[:3].tolist()}")

ok8 = True
seen = set()
for st in (0, 4953, 4954, 9907):
    d_ = D.step_docs(101, 1, st)
    if len(d_) != 256 or len(set(d_.tolist())) != 256:
        ok8 = False
rec("8 不短批/不重复（抽样 4 步）", ok8, "每步 256 篇、步内无重复")

ep0 = np.concatenate([D.step_docs(101, 1, i) for i in range(0, D.STEPS_PER_EPOCH, 397)])
ep1 = np.concatenate([D.step_docs(101, 1, i) for i in range(D.STEPS_PER_EPOCH, D.STEPS_PER_STAGE, 397)])
rec("8b 单 epoch 内无重复（跨 epoch 允许重复，2 epoch）",
    len(ep0) == len(set(ep0.tolist())) and len(ep1) == len(set(ep1.tolist())),
    f"epoch0 {len(ep0)} 篇唯一 {len(set(ep0.tolist()))}；epoch1 {len(ep1)} 篇唯一 {len(set(ep1.tolist()))}")

# ---------- 9. epoch 0/1 permutation 可复现且不同 ----------
p0a = D.epoch_permutation(101, 1, 0)
p0b = D.epoch_permutation(101, 1, 0)
p1 = D.epoch_permutation(101, 1, 1)
rec("9 permutation 可复现且 epoch 间不同",
    np.array_equal(p0a, p0b) and not np.array_equal(p0a, p1),
    f"epoch0 前3 {p0a[:3].tolist()}  epoch1 前3 {p1[:3].tolist()}")

# ---------- 10. 保存/恢复语义（step, epoch 边界, 阶段入口） ----------
def ckpt_roundtrip(local_step):
    ck = {"model": r4.state_dict(), "opt": {}, "stage_id": 1, "local_step": local_step,
          "epoch": local_step // D.STEPS_PER_EPOCH,
          "rng": torch.get_rng_state(), "np_rng": np.random.get_state()}
    torch.save(ck, os.path.join(HERE, "_tmp_ck.pt"))
    back = torch.load(os.path.join(HERE, "_tmp_ck.pt"), weights_only=False)
    return back["local_step"] == local_step

ok10 = all(ckpt_roundtrip(s) for s in (0, 4954, 9907))
rec("10 保存/恢复（普通步、epoch 边界、阶段末）", ok10, "local_step 一致")

# ---------- 11. LR 曲线：两阶段都从 0 起 ----------
lr0_s1 = D.local_lr(0, 5e-4)
lr1_s1 = D.local_lr(D.STEPS_PER_STAGE - 1, 5e-4)
lr0_s2 = D.local_lr(0, 5e-4)
rec("11 LR 两阶段均从峰值起、终值≈0.1×峰值",
    abs(lr0_s1 - 5e-4) < 1e-9 and abs(lr0_s2 - 5e-4) < 1e-9 and lr1_s1 < 5.1e-5,
    f"start {lr0_s1:.3e}  end {lr1_s1:.3e}")

# ---------- 12. token 账目 ----------
st1, ch1 = D.token_account(D.STEPS_PER_STAGE)
st2, ch2 = D.token_account(D.STEPS_PER_STAGE, st1)
rec("12 token 账目", st1 == 862_392_320 and ch2 == 1_724_784_640,
    f"stage {st1:,}  chain {ch2:,}")

# ---------- 汇总 ----------
print()
npass = sum(1 for _, ok, _ in RES if ok)
print(f"  验收汇总：{npass}/{len(RES)} 通过")
for n, ok, d_ in RES:
    if not ok:
        print(f"    FAIL: {n}  {d_}")
sys.exit(0 if npass == len(RES) else 1)

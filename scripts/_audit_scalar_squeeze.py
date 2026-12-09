# -*- coding: utf-8 -*-
"""逐处审计：矩阵语义 block 里，哪些操作把语义压回了标量？

逐行核对 cls_understanding.BiMatrixBlock.forward 的每个张量形状变化。
"""
import torch
import torch.nn as nn

print(__doc__)
print("=" * 100)
print("BiMatrixBlock.forward 逐行形状账（设 B=batch, T=序列长, r=行数, d=列宽, H=头数, nh=d/H）")
print("=" * 100)
rows = [
    ("输入 x", "(B,T,r,d)", "矩阵语义状态", ""),
    ("h = ln1(x)", "(B,T,r,d)", "行归一化（slot/row/block）", "保持"),
    ("q,k,v = _Linear(h)", "(B,T,r,d)", "**每行共享**的 d×d 右乘", "保持"),
    ("split()", "(B,T,H,r,nh)", "按列切头", "保持"),
    ("scores = einsum(q,k)", "(B,H,T,S)", "★ Frobenius 内积：l 和 m 都被求和消掉",
     "**压成标量**"),
    ("scores.softmax(-1)", "(B,H,T,S)", "在位置维 s 上归一", "标量"),
    ("ctx = einsum(scores,v)", "(B,T,H,r,nh)", "按位置加权求和，行为单位", "恢复"),
    ("ctx -> reshape", "(B,T,r,d)", "沿列拼回", "保持"),
    ("x = x + o(ctx)", "(B,T,r,d)", "每行共享的 d×d 输出投影", "保持"),
    ("h2 = ln2(x)", "(B,T,r,d)", "行归一化", "保持"),
    ("MLP: fc1/fc2", "(B,T,r,d)", "固定模式下逐行共享 1×1 conv", "保持"),
    ("block 输出", "(B,T,r,d)", "残差相加", "保持"),
    ("ln_f", "(B,T,r,d)", "行归一化", "保持"),
    ("out_pool: einsum(r,bt rd->btd)", "(B,T,d)", "★ r 行加权求和成 1 个 d 维向量",
     "**合并且降维**"),
    ("head: Linear(d,V)", "(B,T,V)", "分类/输出头", "-"),
]
print(f"{'操作':<38}{'输出形状':<18}{'说明':<44}{'是否压缩'}")
print("-" * 100)
for op, shp, desc, comp in rows:
    print(f"{op:<38}{shp:<18}{desc:<44}{comp}")
print()
print("=" * 100)
print("结论")
print("=" * 100)
print("""
【真正的压缩只有两处】

1) scores = einsum("bthml,bshml->bhts")     ← 你说的问题在这里
   整头 r×nh 个元素求和成 1 个标量。后果：
     · r 行被迫**共用一个注意力分布**（softmax 只在位置维做）
     · "每行是一路独立语义"这个设计意图，在注意力这一步被抹掉了
     · 要让 softmax 把分数拉回 N(0,1)，必须除以 √(r·nh) —— 而 r 出现的
       唯一原因就是"把 r 行一起收缩了"。**若不收缩，根号里就根本不该有 r。**
   => 这正是"除以 √r 等于又压缩特征"的来源。

2) out_pool: (B,T,r,d) -> (B,T,d)
   r 行加权求和。但注意：这一步**不损失表达能力**——因为
     Σᵢ aᵢ·(W_head xᵢ) = W_head(Σᵢ aᵢ xᵢ)
   head 是线性的，先池化再投影 ≡ 先投影再池化。
   所以它只是把 (r·d) 维接一个线性层，**等价于一个 r·d -> V 的线性头**。
   => 不是问题，但"pool 才省参数"这个说法要改：真正的省参数来自
      低秩/权重绑定，不是来自 pull。

【保持不变的地方（没有问题）】
   q/k/v/o、MLP（1×1 conv）、两种归一化、残差 —— 全都是 (B,T,r,d) 逐行操作。

【修法：把 scores 改成"每行一个分数"】
   现在: einsum("bthml,bshml->bhts")     -> (B,H,T,S)      1 个标量/对
   改为: einsum("bthml,bshml->bhtsl")    -> (B,H,T,S,r)    r 个标量/对
   即 q 和 k 只在 **列维 m** 上收缩，**行维 l 保留**：
        score(i,j,row) = <q[i,row,:], k[j,row,:]>
   于是：
     · 每行有自己的注意力分布（softmax 仍只在 s 上做，不跨行）
     · 放缩因子变成 1/√nh —— **根号里不再有 r**，r=8 的病态缩放自然消失
     · ctx 从 (B,H,T,S,r) 加权回 (B,T,H,r,nh)，形状不变
   代价：scores 张量 ×r，注意力打分 FLOPs ×r（这是"不压缩"的真实价格）
""")

# -*- coding: utf-8 -*-
"""参数量 / 计算量 / 缓存 报表（纯解析，不训练）。

FLOPs 口径：只计矩阵乘的乘加（2 flop/MAC），不计 softmax/exp、LN、逐行偏置与读出；
标准侧与改进侧同口径，比值可用，绝对值偏低约 1.5~2x。
"""
from model_matrix_loop import MatrixLoopConfig, MatrixLoopLM


def block_flops(d, T, r):
    """每个 Block、每个 token（含 r 行）的前向 FLOPs。"""
    proj = 8 * r * d * d            # Wqkv: 3r·d²；Wo: r·d²
    attn = 4 * r * r * T * d        # r² 张 (QK + AV)
    mlp = 16 * r * d * d            # r 行 × (d→4d→d)
    return proj, attn, mlp


def standard_block_flops(d, T):
    return 8 * d * d + 4 * T * d + 16 * d * d


def cfg(d, L, H, V=6400, r=4, K=1):
    return MatrixLoopConfig(vocab_size=V, block_size=512, d=d, r=r,
                            n_layer=L, n_head=H, n_rounds=K)


def report(tag, d, L, H, V=6400, T=512, r=4, B=8):
    print(f"\n===== {tag}: d={d} L={L} H={H} V={V} r={r} T={T} B={B} =====")
    std_params = V * d + 512 * d + L * (12 * d * d + 9 * d) + 2 * d
    print(f"标准 Transformer（同 d/L/V，GELU MLP，无 GQA）≈ {std_params/1e6:.2f}M")
    for K in (1, 2, 3):
        m = MatrixLoopLM(cfg(d, L, H, V, r, K))
        b = m.param_breakdown()
        print(f"  K={K}: total={b['total']/1e6:.3f}M  blocks={b['blocks']/1e6:.3f}M "
              f"wte={b['wte']/1e6:.3f}M wpe={b['wpe']/1e6:.3f}M row_base={b['row_base']} "
              f"gates={b['readout_gates']} loop={b['loop_gates']}")

    p, a, ml = block_flops(d, T, r)
    tot = p + a + ml
    sb = standard_block_flops(d, T)
    head = 2 * V * d
    print(f"  block FLOPs/token: proj={p/1e6:.2f}M attn={a/1e6:.2f}M mlp={ml/1e6:.2f}M "
          f"total={tot/1e6:.2f}M  (标准 {sb/1e6:.2f}M)")
    print(f"  单轮 Block 倍数 {tot/sb:.2f}x   其中 proj {p/(8*d*d):.0f}x  "
          f"attn {a/(4*T*d):.0f}x  mlp {ml/(16*d*d):.0f}x")
    for K in (1, 2, 3):
        e2e = (K * tot + head) / (sb + head)
        print(f"  K={K}: Block 栈 {K*tot/sb:.2f}x | 含词表头端到端 {e2e:.2f}x")

    kv_std = 2 * L * T * d * 2 / 2**20
    kv_ours = 2 * L * T * r * d * 2 * K / 2**20
    print(f"  KV cache @T={T}: 标准 {kv_std:.1f} MiB -> 本模型 {kv_ours:.1f} MiB "
          f"({kv_ours/kv_std:.0f}x)")
    act = 10 * K * L * B * T * r * d * 2 / 2**20
    print(f"  训练激活(粗算 10·K·L·B·T·r·d·2B): {act:.0f} MiB @B={B}")


if __name__ == "__main__":
    report("A 代理规模(规范 §2)", 256, 4, 4)
    report("B d=768 GPT-2 规模", 768, 8, 8)
    report("C d=512 GPT-2 规模", 512, 8, 8)
    print("\n===== r 扫描 (d=256, L=4, T=512, K=2) =====")
    for r in (1, 2, 4, 8):
        p, a, ml = block_flops(256, 512, r)
        sb = standard_block_flops(256, 512)
        print(f"  r={r}: Block 倍数 {(p+a+ml)/sb:.2f}x   "
              f"KV {(2*4*512*r*256*2*2)/2**20:.1f} MiB")

# -*- coding: utf-8 -*-
"""等价性验证：r=1 必须与 HuggingFace GPT-2 逐位一致；r>1 在 row_emb=gate=0 时必须退化。

用法: python3 verify_r1.py
"""
import torch

from gpt2_matrix import GPT2Matrix

MAP = [
    ("wte.weight", "transformer.wte.weight"),
    ("wpe.weight", "transformer.wpe.weight"),
    ("ln_f.weight", "transformer.ln_f.weight"),
    ("ln_f.bias", "transformer.ln_f.bias"),
]
for i in range(12):
    for a, b in [("ln_1", "ln_1"), ("ln_2", "ln_2")]:
        MAP += [(f"blocks.{i}.{a}.weight", f"transformer.h.{i}.{b}.weight"),
                (f"blocks.{i}.{a}.bias", f"transformer.h.{i}.{b}.bias")]
    for a, b in [("attn.c_attn", "attn.c_attn"), ("attn.c_proj", "attn.c_proj"),
                 ("mlp.c_fc", "mlp.c_fc"), ("mlp.c_proj", "mlp.c_proj")]:
        MAP += [(f"blocks.{i}.{a}.weight", f"transformer.h.{i}.{b}.weight"),
                (f"blocks.{i}.{a}.bias", f"transformer.h.{i}.{b}.bias")]


def main():
    from transformers import GPT2LMHeadModel

    torch.manual_seed(0)
    hf = GPT2LMHeadModel.from_pretrained("gpt2").eval().float()
    sd = hf.state_dict()

    mine = GPT2Matrix(r=1).eval().float()
    new = {}
    for k_mine, k_hf in MAP:
        w = sd[k_hf].clone()
        # HF GPT-2 用 Conv1D：weight 是 (in, out)，nn.Linear 要 (out, in)
        if k_mine.endswith(("c_attn.weight", "c_proj.weight", "c_fc.weight")):
            w = w.t().contiguous()
        new[k_mine] = w
    missing, unexpected = mine.load_state_dict(new, strict=False)
    print("  载入 HF 权重：missing =", list(missing), " unexpected =", list(unexpected))

    n_hf = sum(p.numel() for p in hf.parameters())
    n_me = mine.n_params()
    print(f"  参数量  HF {n_hf:,}   mine {n_me:,}   差 {n_me - n_hf}")

    idx = torch.randint(0, 50257, (2, 64))
    with torch.no_grad():
        lg_hf = hf(idx).logits
        lg_me = mine.logits(idx)
    d = (lg_hf - lg_me).abs()
    print(f"  r=1 logits 最大绝对误差 {d.max().item():.3e}  均值 {d.mean().item():.3e}")
    print(f"           相对误差 {d.max().item() / lg_hf.abs().max().item():.3e}")

    # r>1 在 row_emb=gate=0 时应严格退化到 r=1
    for r in (2, 3, 4):
        m2 = GPT2Matrix(r=r).eval().float()
        sd2 = {k.replace("blocks.", "blocks."): v for k, v in new.items()}
        m2.load_state_dict(sd2, strict=False)
        with torch.no_grad():
            m2.row_emb.zero_()
            m2.gate.zero_()
            lg2 = m2.logits(idx)
        d2 = (lg_hf - lg2).abs()
        print(f"  r={r}（row_emb=gate=0）与 GPT-2 最大误差 {d2.max().item():.3e}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""把验收通过的润色稿落到工作区（用户已授权替换）。"""
import os, re, shutil

SRC = os.path.dirname(os.path.abspath(__file__))
WS  = r"C:\Users\34318\Desktop\稀疏宽度投稿"
IEEE = os.path.join(WS, "01_T-ETCI投稿")
ARX  = os.path.join(WS, "02_arXiv预印本")

ACK_OLD = r"The authors used an AI language model (\textit{[tool name and version]}) to assist with language editing and polishing of the manuscript."
ACK_NEW = r"The authors used an AI language model (DeepSeek Harness, qwen4-max model) to assist with language editing and polishing of the manuscript."

def transform(text):
    # 去掉顶部的元注释块（% ==== ... % ====）
    text = re.sub(r"% ={10,}\n.*?% ={10,}\n", "", text, count=1, flags=re.DOTALL)
    # 去掉 IEEE 版致谢前的占位提示注释
    text = text.replace("% IEEE policy requires disclosure of AI-assisted text. Fill in the actual\n", "")
    text = text.replace("% tool name/version before submission; keep this section in the camera-ready.\n", "")
    # 图名还原为工作区原文件名
    text = text.replace("fig_arch_en.png", "fig_arch.png").replace("fig_curve_en.png", "fig_curve.png")
    # 填写 AI 披露
    assert ACK_OLD in text, "ack placeholder not found"
    text = text.replace(ACK_OLD, ACK_NEW)
    return text

for src_name, dst in [("main_ieee_polished.tex", os.path.join(IEEE, "main_ieee.tex")),
                      ("main_arxiv_polished.tex", os.path.join(ARX, "main.tex"))]:
    t = open(os.path.join(SRC, src_name), encoding="utf-8").read()
    t = transform(t)
    open(dst, "w", encoding="utf-8", newline="\n").write(t)
    print("wrote", dst)

# 英文图覆盖 01 / 02（04_图表 的中文图保留，供中文报告用）
for dst_dir in [IEEE, ARX]:
    shutil.copyfile(os.path.join(SRC, "fig_arch_en.png"),  os.path.join(dst_dir, "fig_arch.png"))
    shutil.copyfile(os.path.join(SRC, "fig_curve_en.png"), os.path.join(dst_dir, "fig_curve.png"))
    print("figs ->", dst_dir)

ABSTRACT = ("Widening a transformer is the most direct way to add capacity, but attention projections and the "
"feed-forward network scale quadratically with width. This paper studies a different way to obtain width. A token's "
"representation is expanded to S*d and split into S lanes; each lane carries its own query, key, value, and output "
"projections and its own causal attention history, and the lanes exchange information only inside a single token, "
"through an attention over S elements. The feed-forward network is shared across lanes, so its parameters do not grow "
"with S. Structurally, the model differs from a dense model of width S*d only in having block-diagonal projections and "
"lane-tied feed-forward weights. At the 26M-parameter baseline scale, on 862M training tokens, with three seeds and "
"paired comparison, the S=2 laned model (44.9M parameters) lowers validation loss by 0.0371 +/- 0.0082 relative to a "
"standard 512-wide baseline (25.8M), with all three seeds agreeing in sign; per-token per-layer compute is 7.65M versus "
"3.17M multiply-accumulates. A dense 1024-wide model (96.7M, 11.97M) reaches 0.155 below the baseline; the laned model "
"therefore recovers roughly a quarter of dense widening's benefit at under half its parameters and 64 percent of its "
"per-layer compute. The design is not free: fragmented operators make it 27 percent slower than the dense model in "
"wall-clock despite lower floating-point cost, and its per-lane output projections contradict the recently argued "
"requirement that aggregation points remain full-rank.")
open(os.path.join(ARX, "abstract.txt"), "w", encoding="ascii", newline="\n").write(ABSTRACT + "\n")
print("abstract.txt chars:", len(ABSTRACT))
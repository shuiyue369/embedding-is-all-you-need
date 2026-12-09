# -*- coding: utf-8 -*-
"""从全量 matv2 模型取一个真实 token 的 32×32 语义矩阵，存 npz 供画图。"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cls_understanding import TASKS, encode
from analyze_features import load_model


@torch.no_grad()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab, train_rows, val_rows, test_rows, arch = \
        load_model("ckpt_senti_matv2.pt", "senti", 0, device)
    model.eval()

    # 取一条较长的测试句子
    text, label = max(test_rows, key=lambda r: len(r[0]))
    X, M = encode([text], vocab, 128)
    ids, mk = X.to(device), M.to(device)
    B, T = ids.shape

    captured = {}

    def hook(mod, inp, out):
        captured["x"] = inp[0].detach().cpu()      # block2 的输入（block1 的输出）
        captured["out"] = out.detach().cpu()

    h = model.blocks[1].register_forward_hook(hook)
    model(ids, mk)
    h.remove()

    xm = captured["x"][0]           # (T,32,32)
    L = int((~mk[0]).sum().item())
    t = L // 2
    mat = xm[t].numpy().astype(np.float64)      # 中间 token 的语义矩阵
    gain = model.blocks[1].ln1.gain.detach().cpu().numpy().astype(np.float64)
    print(f"text={text[:30]!r} len={L} token={t} label={label}")

    # 三种归一化的结果也一并算出（在 CPU 上，纯 numpy）
    rms_col = np.sqrt((mat ** 2).mean(axis=0, keepdims=True))       # 按槽：沿行
    slot_norm = mat / rms_col * gain
    flat_mean, flat_std = mat.mean(), mat.std()
    flat_norm = (mat - flat_mean) / flat_std
    rms_row = np.sqrt((mat ** 2).mean(axis=1, keepdims=True))       # 按行：沿列
    row_norm = mat / rms_row
    np.savez_compressed("norm_demo.npz", mat=mat, gain=gain,
                        slot_norm=slot_norm, flat_norm=flat_norm, row_norm=row_norm)
    print("saved norm_demo.npz")


if __name__ == "__main__":
    main()

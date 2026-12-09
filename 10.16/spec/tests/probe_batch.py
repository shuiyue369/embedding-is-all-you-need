# -*- coding: utf-8 -*-
"""实测 batch 大小上限：显存 + 吞吐，OOM 安全捕获。

只做前向+反向+一步优化器，测峰值显存与 ms/step。
"""
import sys

import torch

sys.path.insert(0, r"10.16\spec\models")
from rowmodel_spec import SpecTransformer  # noqa

DEV = "cuda"
V, d, L, blocks = 4002, 256, 128, 5


def probe(r, batch, iters=4):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        torch.manual_seed(0)
        m = SpecTransformer(V, d=d, r=r, n_blocks=blocks, mlp="3d",
                            causal=True).to(DEV)
        ids = torch.randint(0, V, (batch, L), device=DEV)
        y = torch.randint(0, V, (batch, L), device=DEV)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        for i in range(iters + 2):
            if i == 2:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                import time
                t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(ids)
                loss = torch.nn.functional.cross_entropy(o.reshape(-1, V),
                                                         y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        ms = (time.time() - t0) / iters * 1000
        peak = torch.cuda.max_memory_allocated() / 1e9
        del m, opt, ids, y, o, loss
        torch.cuda.empty_cache()
        return ms, peak, None
    except torch.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        return None, None, "OOM"
    except RuntimeError as e:
        torch.cuda.empty_cache()
        return None, None, ("OOM" if "out of memory" in str(e).lower()
                            else f"{type(e).__name__}: {e}"[:60])


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"总显存: {torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB")
    print()
    print(f"{'r':>2}{'batch':>7}{'ms/step':>10}{'峰值GB':>9}{'步数':>8}"
          f"{'总分钟':>8}  状态")
    for r in (1, 4):
        for batch in (32, 64, 96, 128):
            steps = 82000000 // (batch * L)
            ms, peak, err = probe(r, batch)
            if err:
                print(f"{r:>2}{batch:>7}{'-':>10}{'-':>9}{steps:>8}{'-':>8}  {err}")
                continue
            print(f"{r:>2}{batch:>7}{ms:>10.0f}{peak:>9.2f}{steps:>8}"
                  f"{ms*steps/1000/60:>8.0f}  OK")

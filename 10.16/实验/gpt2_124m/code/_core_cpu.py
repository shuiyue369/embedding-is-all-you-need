import time
import torch
from gpt2_matrix import build

torch.manual_seed(0)
m = build(r=4, extra=False)
print("  r=4 core 参数 %s" % f"{m.n_params():,}")
print("  含 Bp/bq/n1g:", any(("Bp" in n) or (".bq" in n) or ("n1g" in n) for n, _ in m.named_parameters()))
print("  含 row_emb/gate:", any(n in ("row_emb", "gate") for n, _ in m.named_parameters()))

x = torch.randint(0, 50257, (2, 64))
y = torch.randint(0, 50257, (2, 64))
t0 = time.time()
s_raw, c = m.loss(x, y, chunk=64, reduction="sum")
s_raw.backward()
print(f"  CPU 前向+反向 OK，loss {float(s_raw)/float(c):.4f}，tokens {int(c)}，用时 {time.time()-t0:.1f}s")
g = sum(1 for p in m.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
print(f"  有梯度的参数张量 {g} / {sum(1 for _ in m.parameters())}")

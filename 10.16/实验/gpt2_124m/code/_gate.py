import torch
import os

for name in ("r3_full", "r4_full"):
    p = f"/root/exp/ckpt/{name}.pt"
    if not os.path.exists(p):
        continue
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["model"]
    g = sd.get("gate")
    r = ck.get("r")
    print(f"  {name}: step {ck.get('step')}  r={r}")
    if g is not None:
        print(f"    gate = {[round(float(x), 4) for x in g.flatten().tolist()]}   |gate| = {float(g.float().norm()):.5f}")
        # 等效行权重 w
        t = [0.0] + [float(x) for x in g.flatten().tolist()] + [0.0]
        w = [1.0 / r + t[i] - t[i + 1] for i in range(r)]
        print(f"    w    = {[round(x, 4) for x in w]}    |w| = {sum(x*x for x in w)**0.5:.4f}（等权时为 {1/r* r**0.5:.4f}）")
    else:
        print("    无 gate（r=1）")

import sys, torch
sys.path.insert(0, "/root/exp/code")
ck = torch.load("/root/exp/ckpt/r4rn_full.pt", map_location="cpu", weights_only=False)
r = ck["r"]; sd = ck["model"]; st = ck.get("step")
rg = float(ck.get("args", {}).get("row_norm", 0) or 0)
print(f"  r4rn  step {st}  行归一化 γ={rg}")
g = sd.get("gate")
print(f"  gate = {[round(float(x),4) for x in g.flatten().tolist()] if g is not None else None}")
if g is not None:
    t = [0.0] + [float(x) for x in g.flatten().tolist()] + [0.0]
    w = [1.0/r + t[i] - t[i+1] for i in range(r)]
    print(f"  等效行权重 w = {[round(x,4) for x in w]}   |w| = {sum(x*x for x in w)**0.5:.4f}"
          f"（等权 {1/r*r**0.5:.4f}）")
print()
print("  B 的行选择性（λ = 自权重 − 他权重）")
eye = torch.eye(r, dtype=torch.bool)
lams = []
for L in range(12):
    B = sd[f"blocks.{L}.Bp"].float()
    self_w = B[eye].mean().item()
    other = B[~eye].mean().item()
    lams.append(self_w - other)
    if L % 4 == 0:
        print(f"   block {L:>2}  自 {self_w:.4f}  他 {other:.4f}  λ {self_w-other:+.5f}")
print(f"  平均 λ = {sum(lams)/len(lams):+.5f}")
print()
print("  关键对比：")
print(f"  旧版 r=4（step 188）平均 λ = +0.00000，gate |w| 与等权差 0.0001")
print(f"  新版 r=4（step {st}）平均 λ = {sum(lams)/len(lams):+.5f}，gate |w| 与等权差 "
      f"{abs(sum(x*x for x in w)**0.5 - (1/r*r**0.5)):.5f}")
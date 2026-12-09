import sys, torch
sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build
from train_gpt2 import Shards, T
ck = torch.load("/root/exp/ckpt/r4rn_full.pt", map_location="cpu", weights_only=False)
rg = float(ck.get("args", {}).get("row_norm", 0) or 0)
m = build(r=ck["r"], row_gamma=rg).to("cuda").eval()
m.load_state_dict(ck["model"])
sh = Shards(["/root/data/fineweb10B/fineweb_val_000000.bin"])
x, _ = sh.batch([(0, 7), (0, 1007)])
x = x.to("cuda")
caps = []
hs = [b.register_forward_hook(lambda mo, i, o: caps.append(o.detach())) for b in m.blocks]
with torch.no_grad():
    s = m.forward_state(x)
for h in hs: h.remove()

def effrank(z):
    z = z.float().reshape(-1, z.shape[2], z.shape[3])[::8].cpu()
    rk = []
    for M in z:
        sv = torch.linalg.svdvals(M)
        rk.append(float(sv.sum()**2/(sv**2).sum()))
    return sum(rk)/len(rk)

b11 = caps[-1].float()
print(f"  block11 输出（ln_f 之前）行秩 {effrank(b11):.3f}")
print(f"  ln_f(block11)          行秩 {effrank(m.ln_f(b11)):.3f}")
print(f"  四行范数（ln_f 前）: {[round(float(v),2) for v in b11[0,0].norm(dim=-1).tolist()]}")
print(f"  四行范数（ln_f 后）: {[round(float(v),2) for v in m.ln_f(b11)[0,0].norm(dim=-1).tolist()]}")
print(f"  final_state 行秩 {effrank(s):.3f}  （= jsonl 里的 row_effrank）")
import torch
from gpt2_matrix import build

for kw, nm in ((dict(r=1), "r=1"), (dict(r=4), "r=4 full"), (dict(r=4, extra=False), "r=4 core")):
    torch.manual_seed(0)
    m = build(**kw)
    print(f"  {nm:10s} {m.n_params():,}")

torch.manual_seed(1337)
a = build(r=4)
torch.manual_seed(1337)
b = build(r=4, extra=False)
b.load_state_dict(a.state_dict(), strict=False)
a.zero_rows()
b.zero_rows()
idx = torch.randint(0, 50257, (1, 24))
with torch.no_grad():
    d = float((a.logits(idx) - b.logits(idx)).abs().max())
print(f"  两边都退化后 logits 差 = {d:.3e}（应为 0，说明 core 只少了额外参数）")
n_extra = a.n_params() - b.n_params()
print(f"  额外参数共 {n_extra:,} 个（bq/bk/bv + n1g/n2g + Bp）")

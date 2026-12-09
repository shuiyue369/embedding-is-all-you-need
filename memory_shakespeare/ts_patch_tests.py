"""Unit tests required before training."""
import math
import torch
import torch.nn.functional as F

from ts_patch import Cfg, Model, PatchBranch

dev = 'cuda'
cfg = Cfg()
ok = True

# 1 shapes
torch.manual_seed(0)
pb = PatchBranch(cfg).to(dev)
pb.init_patch()
h0 = torch.randn(7, cfg.C, 17, 17, device=dev)
x = F.adaptive_avg_pool2d(F.gelu(pb.mix(h0)), (4, 4))
z = x.flatten(2).transpose(1, 2)
d, att = pb(h0, return_attn=True)
s1 = (tuple(x.shape) == (7, 48, 4, 4) and tuple(z.shape) == (7, 16, 48)
      and tuple(att.shape) == (7, 2, 16, 16) and tuple(d.shape) == (7, 5, 17, 17))
print('test1 shapes %s  %s %s %s %s' % ('PASS' if s1 else 'FAIL', tuple(x.shape),
      tuple(z.shape), tuple(att.shape), tuple(d.shape)))
ok &= s1

# 2 A-arm regression: patch-off equals a base without the branch
torch.manual_seed(1337)
a1 = Model(cfg, 'off', with_patch=True).to(dev).eval()
torch.manual_seed(1337)
a2 = Model(cfg, 'off', with_patch=False).to(dev).eval()
idx = torch.randint(0, 65, (2, 64), device=dev)
with torch.no_grad():
    l1 = a1(idx)
    l2 = a2(idx)
same2 = torch.equal(l1, l2)
keys = [k for k in a2.state_dict() if k in a1.state_dict()]
init_same = all(torch.equal(a1.state_dict()[k], a2.state_dict()[k]) for k in keys)
print('test2 A-arm regression %s  logits_equal=%s shared_init_equal=%s'
      % ('PASS' if (same2 and init_same) else 'FAIL', same2, init_same))
ok &= same2 and init_same

# 3 zero-init equivalence A vs B
torch.manual_seed(1337)
b1 = Model(cfg, 'on').to(dev).eval()
with torch.no_grad():
    lb = b1(idx)
same3 = torch.equal(l1, lb)
print('test3 zero-init equivalence %s  maxdiff %.2e' % ('PASS' if same3 else 'FAIL',
      (l1 - lb).abs().max().item()))
ok &= same3

# 4 causality
torch.manual_seed(3)
m = Model(cfg, 'on').to(dev).eval().float()
x1 = torch.randint(0, 65, (1, 64), device=dev)
x2 = x1.clone()
x2[0, 18:] = (x2[0, 18:] + 1) % 65
with torch.no_grad():
    la = m(x1)[0]
    lc = m(x2)[0]
diff = (la[:18] - lc[:18]).abs().max().item()
print('test4 causality %s  maxdiff %.2e' % ('PASS' if diff <= 1e-6 else 'FAIL', diff))
ok &= diff <= 1e-6

# 4b patch attention does not cross samples
torch.manual_seed(4)
pb2 = PatchBranch(cfg).to(dev).eval()
pb2.init_patch()
h = torch.randn(3, cfg.C, 17, 17, device=dev)
with torch.no_grad():
    d_all, att_all = pb2(h, return_attn=True)
    d_one, att_one = pb2(h[1:2], return_attn=True)
cross = (att_all[1:2] - att_one).abs().max().item()
print('test4b per-sample independence %s  maxdiff %.2e (fp tolerance 1e-6)'
      % ('PASS' if cross < 1e-6 else 'FAIL', cross))
ok &= cross < 1e-6

# 5 gradients
torch.manual_seed(5)
mg = Model(cfg, 'on').to(dev).float()
y = torch.randint(0, 65, (1, 64), device=dev)
loss = F.cross_entropy(mg(idx[:1]).reshape(-1, 65), y.reshape(-1))
loss.backward()
g_out = mg.patch.out.weight.grad.abs().sum().item() + mg.patch.out.bias.grad.abs().sum().item()
g_qkv = mg.patch.qkv.weight.grad.abs().sum().item()
g_mix = mg.patch.mix.weight.grad.abs().sum().item()
s5 = (g_out > 0) and math.isfinite(g_out) and (g_qkv == 0.0) and (g_mix == 0.0)
print('test5 step0 grads out %.3e (nonzero) | qkv %.3e mix %.3e (zero expected)'
      % (g_out, g_qkv, g_mix))
print('test5 %s' % ('PASS' if s5 else 'FAIL'))
ok &= s5

# 5b after a few steps the upstream patch params receive gradient
torch.manual_seed(5)
m2 = Model(cfg, 'on').to(dev).float()
opt = torch.optim.AdamW([p for p in m2.parameters() if p.requires_grad], lr=6e-4)
gen = torch.Generator().manual_seed(1)
for _ in range(10):
    ix = torch.randint(0, 1000, (1, 64), generator=gen)
    xx = torch.randint(0, 65, (1, 64), device=dev)
    yy = torch.randint(0, 65, (1, 64), device=dev)
    opt.zero_grad()
    l = F.cross_entropy(m2(xx).reshape(-1, 65), yy.reshape(-1))
    l.backward()
    opt.step()
opt.zero_grad()
l = F.cross_entropy(m2(xx).reshape(-1, 65), yy.reshape(-1))
l.backward()
gq = m2.patch.qkv.weight.grad.abs().sum().item()
gm = m2.patch.mix.weight.grad.abs().sum().item()
ge = m2.patch.emb.grad.abs().sum().item()
s5b = gq > 0 and gm > 0 and ge > 0
print('test5b after 10 steps: qkv %.3e mix %.3e emb %.3e  %s'
      % (gq, gm, ge, 'PASS' if s5b else 'FAIL'))
ok &= s5b

# 6 params and freeze
torch.manual_seed(1337)
A = Model(cfg, 'off').to(dev)
torch.manual_seed(1337)
B = Model(cfg, 'on').to(dev)
ta = sum(p.numel() for p in A.parameters())
tb = sum(p.numel() for p in B.parameters())
frozen = [n for n, p in A.named_parameters() if not p.requires_grad]
shared_equal = all(torch.equal(A.state_dict()[k], B.state_dict()[k])
                   for k in A.state_dict() if not k.startswith('patch.'))
s6 = ta == tb and len(frozen) == 11 and shared_equal
print('test6 params A %d B %d | frozen %d | shared init equal %s  %s'
      % (ta, tb, len(frozen), shared_equal, 'PASS' if s6 else 'FAIL'))
ok &= s6

print('ALL PASS' if ok else 'SOME FAILED')

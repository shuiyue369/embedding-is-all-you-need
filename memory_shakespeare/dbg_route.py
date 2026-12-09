import torch
import model50 as M
def cfg_of(**kw):
    return type('C', (M.ConfigBase,), dict(kw))()
SMALL = dict(n=4, m=8, stride1=1, stride2=1, n_channel=2, latent_hidden=4, cos_scan=True)
torch.manual_seed(0)
mem = M.ConvMemory50(cfg_of(route=True, route_k=2, **SMALL)).cuda()
z = torch.randn(6, 16, device='cuda')
p, q, gate, ir, ic = mem._route(z)
print('p', p.shape, 'q', q.shape, 'gate', gate.shape)
s = mem.s
ps = torch.arange(s, device='cuda').repeat_interleave(s)
qs = torch.arange(s, device='cuda').repeat(s)
p2 = ps[None].expand(6, s*s).contiguous()
q2 = qs[None].expand(6, s*s).contiguous()
g = torch.ones(6, s*s, device='cuda')
n, st1, st2, C = mem.n, mem.st1, mem.st2, mem.C
idx = torch.arange(n, device='cuda')
rows1 = p2[..., None, None] * st1 + idx[None, None, :, None]
cols1 = q2[..., None, None] * st1 + idx[None, None, None, :]
W1 = mem.M1[:, rows1, cols1]
print('W1', W1.shape)
W1p = W1.permute(1, 2, 0, 3, 4)
A = z.reshape(6, n, n)
dot = torch.einsum('sij,svcij->svc', A, W1p)
print('dot', dot.shape)
rows2 = p2[..., None, None] + idx[None, None, :, None] * st2
cols2 = q2[..., None, None] + idx[None, None, None, :] * st2
D = mem.M2[:, rows2, cols2].permute(1, 2, 0, 3, 4)
print('D', D.shape)
h = torch.randn(6, s*s, C, device='cuda')
rawY = torch.einsum('svc,svcab->scab', h, D)
print('rawY', rawY.shape)

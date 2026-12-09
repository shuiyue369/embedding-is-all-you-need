
import torch, time
torch.backends.cuda.matmul.allow_tf32 = True
dev='cuda'; B,H,T=64,4,256
a0=torch.rand(B,H,T,T,device=dev); a0=a0/a0.sum(-1,keepdim=True)
idx=torch.arange(T,device=dev)
causal=(idx[None,:]<=idx[:,None])
local=((idx[None,:]>=(idx[:,None]-8+1))&causal).float()
dist=((idx[None,:]-idx[:,None]).clamp(min=0).float()/(T-1))*causal

def bench(name, fn, n=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t=time.time()
    for _ in range(n): fn()
    torch.cuda.synchronize(); print('%-26s %.1f ms'%(name,(time.time()-t)/n*1000))

def stats_fp32(a):
    ent=-(a*torch.log(a+1e-9)).sum(-1)
    amax=a.amax(-1)
    v=torch.topk(a,2,-1).values; m=v[...,0]-v[...,1]
    sup=1.0/(a.square().sum(-1)+1e-9)
    sink=a[...,0]
    lm=(a*local).sum(-1)
    md=(a*dist).sum(-1)
    return ent.sum()+amax.sum()+m.sum()+sup.sum()+sink.sum()+lm.sum()+md.sum()

def stats_fp32_entr(a):
    ent=torch.special.entr(a).sum(-1)
    amax=a.amax(-1)
    v=torch.topk(a,2,-1).values; m=v[...,0]-v[...,1]
    sup=1.0/(a.square().sum(-1)+1e-9)
    sink=a[...,0]
    lm=(a*local).sum(-1)
    md=(a*dist).sum(-1)
    return ent.sum()+amax.sum()+m.sum()+sup.sum()+sink.sum()+lm.sum()+md.sum()

def stats_bf16(a):
    b=a.bfloat16()
    ent=-(b*torch.log(b+1e-9)).sum(-1)
    amax=b.amax(-1)
    v=torch.topk(b,2,-1).values; m=v[...,0]-v[...,1]
    sup=1.0/(b.square().sum(-1)+1e-9)
    sink=b[...,0]
    lm=(b*local.bfloat16()).sum(-1)
    md=(b*dist.bfloat16()).sum(-1)
    return ent.float().sum()+amax.float().sum()+m.float().sum()+sup.float().sum()+sink.float().sum()+lm.float().sum()+md.float().sum()

def stats_bf16_detach(a):
    return stats_bf16(a.detach())

def stats_fp32_detach(a):
    return stats_fp32(a.detach())

def run(fn, detach=False, bwd=True):
    a=a0.clone().requires_grad_(True)
    out=fn(a)
    if bwd: out.backward()

for name,fn in [('fp32',stats_fp32),('fp32 entr',stats_fp32_entr),('bf16',stats_bf16)]:
    bench(name+' fwd', lambda fn=fn: run(fn,bwd=False))
    bench(name+' fwd+bwd', lambda fn=fn: run(fn,bwd=True))
bench('fp32 detach fwd', lambda: run(stats_fp32_detach,bwd=False))
bench('bf16 detach fwd', lambda: run(stats_bf16_detach,bwd=False))
bench('bf16 detach fwd+bwd', lambda: run(stats_bf16_detach,bwd=True))

# entropy variants
def ent_logsoftmax(a):
    la=torch.log_softmax(a,-1); aa=la.exp(); return -(aa*la).sum(-1).sum()
def ent_entr(a): return torch.special.entr(a).sum()
def ent_manual(a): return -(a*torch.log(a+1e-9)).sum()
bench('ent logsoftmax fwd+bwd', lambda: (lambda a: ent_logsoftmax(a).backward())(a0.clone().requires_grad_(True)))
bench('ent entr fwd+bwd', lambda: (lambda a: ent_entr(a).backward())(a0.clone().requires_grad_(True)))
bench('ent manual fwd+bwd', lambda: (lambda a: ent_manual(a).backward())(a0.clone().requires_grad_(True)))

# top2 variants
def t_topk(a):
    v=torch.topk(a,2,-1).values; return (v[...,0]-v[...,1]).sum()
def t_scatter(a):
    mx,ix=a.max(-1); a2=a.scatter(-1,ix.unsqueeze(-1),-1e9).max(-1).values; return (mx-a2).sum()
bench('top2 topk fwd+bwd', lambda: (lambda a: t_topk(a).backward())(a0.clone().requires_grad_(True)))
bench('top2 scatter fwd+bwd', lambda: (lambda a: t_scatter(a).backward())(a0.clone().requires_grad_(True)))

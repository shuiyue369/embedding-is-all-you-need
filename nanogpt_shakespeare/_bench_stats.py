
import torch, time, math
torch.backends.cuda.matmul.allow_tf32 = True
dev='cuda'
B,H,T=64,4,256
a0=torch.rand(B,H,T,T,device=dev)
a0=a0/a0.sum(-1,keepdim=True)
idx=torch.arange(T,device=dev)
causal=(idx[None,:]<=idx[:,None])
local=((idx[None,:]>=(idx[:,None]-8+1))&causal).float()
dist=((idx[None,:]-idx[:,None]).clamp(min=0).float()/(T-1))*causal

def bench(name, fn, n=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t=time.time()
    for _ in range(n): fn()
    torch.cuda.synchronize(); print('%-12s %.1f ms'%(name,(time.time()-t)/n*1000))

def fwd_only():
    a=a0.clone().requires_grad_(True)
    ent=-(a*torch.log(a+1e-9)).sum(-1)
    amax=a.amax(-1)
    top2=torch.topk(a,2,-1).values
    m=top2[...,0]-top2[...,1]
    sup=1.0/(a.square().sum(-1)+1e-9)
    sink=a[...,0]
    lm=(a*local).sum(-1)
    md=(a*dist).sum(-1)
    out=(ent.sum()+amax.sum()+m.sum()+sup.sum()+sink.sum()+lm.sum()+md.sum())
    return out

def fwd_bwd():
    a=a0.clone().requires_grad_(True)
    ent=-(a*torch.log(a+1e-9)).sum(-1)
    amax=a.amax(-1)
    top2=torch.topk(a,2,-1).values
    m=top2[...,0]-top2[...,1]
    sup=1.0/(a.square().sum(-1)+1e-9)
    sink=a[...,0]
    lm=(a*local).sum(-1)
    md=(a*dist).sum(-1)
    out=(ent.sum()+amax.sum()+m.sum()+sup.sum()+sink.sum()+lm.sum()+md.sum())
    out.backward()

bench('all fwd', fwd_only)
bench('all fwd+bwd', fwd_bwd)

def one(kind):
    a=a0.clone().requires_grad_(True)
    if kind=='ent': out=-(a*torch.log(a+1e-9)).sum(-1).sum()
    elif kind=='max': out=a.amax(-1).sum()
    elif kind=='top2':
        v=torch.topk(a,2,-1).values; out=(v[...,0]-v[...,1]).sum()
    elif kind=='sup': out=(1.0/(a.square().sum(-1)+1e-9)).sum()
    elif kind=='sink': out=a[...,0].sum()
    elif kind=='local': out=(a*local).sum(-1).sum()
    elif kind=='dist': out=(a*dist).sum(-1).sum()
    out.backward()
for k in ['ent','max','top2','sup','sink','local','dist']:
    bench(k, lambda k=k: one(k))

# matmul baseline
q=torch.randn(B,H,T,32,device=dev,requires_grad=True); kk=torch.randn(B,H,T,32,device=dev,requires_grad=True); v=torch.randn(B,H,T,32,device=dev,requires_grad=True)
def mm():
    s=q@kk.transpose(-2,-1)/math.sqrt(32); a=torch.softmax(s,-1); y=a@v; y.sum().backward()
bench('qk+sm+av', mm)

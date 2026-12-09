import torch, torch.nn as nn, torch.nn.functional as F, sys
sys.path.insert(0, r"C:\Users\34318\Desktop\embedding is all you need\grouped_attention_lab")
from model import CausalSelfAttention
dev="cuda"; B,T=16,640; torch.set_float32_matmul_precision("high")

class Coarse(nn.Module):
    def __init__(self, d=128, nh=4, g=5):
        super().__init__(); self.d,self.nh,self.hd,self.g=d,nh,d//nh,g
        self.qkv=nn.Linear(d,3*d,bias=False); self.proj=nn.Linear(d,d,bias=False)
        self.pool=nn.Parameter(torch.zeros(nh,g)); self.nk=nn.Parameter(torch.zeros(nh,1,self.hd)); self.nv=nn.Parameter(torch.zeros(nh,1,self.hd))
        self.cache={}
    def forward(self,x):
        B,T,C=x.shape; g,nh,hd=self.g,self.nh,self.hd; ng=T//g
        q,k,v=self.qkv(x).split(C,2); q=q.view(B,T,nh,hd); k=k.view(B,T,nh,hd); v=v.view(B,T,nh,hd)
        kg=k.view(B,ng,g,nh,hd); vg=v.view(B,ng,g,nh,hd)
        w=torch.softmax(self.pool,-1); wv=w.t().view(1,1,g,nh,1)
        ks=(kg*wv).sum(2).transpose(1,2); vs=(vg*wv).sum(2).transpose(1,2)
        ks=torch.cat([self.nk.unsqueeze(0).expand(B,-1,-1,-1),ks],2); vs=torch.cat([self.nv.unsqueeze(0).expand(B,-1,-1,-1),vs],2)
        qc=q.transpose(1,2)
        sc=torch.matmul(qc,ks.transpose(-1,-2))*(hd**-0.5)
        cm=torch.arange(ng,device=x.device)[None,:] < (torch.arange(T,device=x.device)//g)[:,None]
        cm=torch.cat([torch.ones(T,1,dtype=torch.bool,device=x.device),cm],1)[None,None]
        sc=sc.masked_fill(~cm,torch.finfo(sc.dtype).min)
        at=torch.softmax(sc,-1)
        yc=torch.matmul(at,vs).transpose(1,2).reshape(B,T,C)
        return self.proj(yc)

class ManualFull(nn.Module):
    def __init__(self,d=128,nh=4):
        super().__init__(); self.qkv=nn.Linear(d,3*d,bias=False); self.proj=nn.Linear(d,d,bias=False); self.nh=nh; self.hd=d//nh
    def forward(self,x):
        B,T,C=x.shape
        q,k,v=self.qkv(x).split(C,2)
        q=q.view(B,T,self.nh,self.hd).transpose(1,2); k=k.view(B,T,self.nh,self.hd).transpose(1,2); v=v.view(B,T,self.nh,self.hd).transpose(1,2)
        sc=torch.matmul(q,k.transpose(-1,-2))*(self.hd**-0.5)
        cm=torch.tril(torch.ones(T,T,dtype=torch.bool,device=x.device))
        sc=sc.masked_fill(~cm,torch.finfo(sc.dtype).min)
        at=torch.softmax(sc,-1)
        y=torch.matmul(at,v).transpose(1,2).reshape(B,T,C)
        return self.proj(y)

def bench(name,m,iters=10,profile=False):
    m=m.to(dev); x=torch.randn(B,T,128,device=dev)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3)
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16): y=m(x)
        y.float().square().mean().backward(); opt.step()
    for _ in range(3): step()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0=torch.cuda.Event(True); t1=torch.cuda.Event(True)
    t0.record()
    for _ in range(iters): step()
    t1.record(); torch.cuda.synchronize()
    print(f"{name:20s} {t0.elapsed_time(t1)/iters:7.2f} ms peak={torch.cuda.max_memory_allocated()/2**20:6.0f} MiB")
    if profile:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            for _ in range(2): step()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12))
bench("full sdpa", CausalSelfAttention(128,4), profile=True)
bench("manual full", ManualFull(128,4), profile=True)
bench("coarse manual", Coarse(128,4,5), profile=True)

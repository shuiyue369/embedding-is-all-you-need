import torch, torch.nn as nn, torch.nn.functional as F, time
dev="cuda"; B,T=16,640; torch.set_float32_matmul_precision("high")
g,W=5,2; Wg=W*g; ng=T//g

class LocalBMM(nn.Module):
    def __init__(self,d=128,nh=4):
        super().__init__(); self.nh=nh; self.hd=d//nh
        self.qkv=nn.Linear(d,3*d,bias=False); self.proj=nn.Linear(d,d,bias=False); self.cache={}
    def mask(self,T,device):
        if T in self.cache: return self.cache[T]
        t=torch.arange(T,device=device)[:,None]; p=torch.arange(Wg,device=device)[None,:]
        m=((t-(Wg-1)+p)>=0)&(p>=g-1-(t%g))
        self.cache[T]=m; return m
    def forward(self,x):
        B,T,C=x.shape; nh,hd=self.nh,self.hd
        q,k,v=self.qkv(x).split(C,2)
        k=k.view(B,T,nh,hd); v=v.view(B,T,nh,hd)
        q=q.view(B,ng,g,nh,hd).permute(0,1,3,2,4)  # B,ng,nh,g,hd
        kp=F.pad(k,(0,0,0,0,g,0)); vp=F.pad(v,(0,0,0,0,g,0))
        kw=kp.unfold(1,2*g,g).permute(0,1,4,2,3).permute(0,1,3,2,4)  # B,ng,nh,2g,hd
        vw=vp.unfold(1,2*g,g).permute(0,1,4,2,3).permute(0,1,3,2,4)
        qf=q.reshape(B*ng*nh,g,hd); kf=kw.reshape(B*ng*nh,Wg,hd); vf=vw.reshape(B*ng*nh,Wg,hd)
        sc=torch.bmm(qf,kf.transpose(1,2))*(hd**-0.5)
        # mask [ng,g,Wg] -> [B*ng*nh,g,Wg]
        m=self.mask(T,x.device).view(ng,g,Wg).unsqueeze(0).unsqueeze(0).expand(B,nh,ng,g,Wg).reshape(B*ng*nh,g,Wg)
        sc=sc.masked_fill(~m,torch.finfo(sc.dtype).min)
        at=torch.softmax(sc,-1)
        y=torch.bmm(at,vf).reshape(B,ng,nh,g,hd).permute(0,1,3,2,4).reshape(B,T,C)
        return self.proj(y)

class LocalLag(nn.Module):
    def __init__(self,d=128,nh=4):
        super().__init__(); self.nh=nh; self.hd=d//nh
        self.qkv=nn.Linear(d,3*d,bias=False); self.proj=nn.Linear(d,d,bias=False); self.cache={}
    def mask(self,T,device):
        if T in self.cache: return self.cache[T]
        t=torch.arange(T,device=device)[:,None]; p=torch.arange(Wg,device=device)[None,:]
        m=((t-(Wg-1)+p)>=0)&(p>=g-1-(t%g))
        self.cache[T]=m; return m
    def forward(self,x):
        B,T,C=x.shape; nh,hd=self.nh,self.hd
        q,k,v=self.qkv(x).split(C,2)
        q=q.view(B,T,nh,hd).transpose(1,2)  # B,nh,T,hd
        k=k.view(B,T,nh,hd).transpose(1,2); v=v.view(B,T,nh,hd).transpose(1,2)
        kp=F.pad(k,(0,0,Wg-1,0)); vp=F.pad(v,(0,0,Wg-1,0))
        sc=torch.empty(B,nh,T,Wg,device=x.device,dtype=q.dtype)
        for l in range(Wg):
            ks=kp[:,:,l:l+T,:]
            sc[...,l]=(q*ks).sum(-1)
        sc=sc*(hd**-0.5)
        m=self.mask(T,x.device)
        sc=sc.masked_fill(~m,torch.finfo(sc.dtype).min)
        at=torch.softmax(sc,-1)
        y=torch.zeros(B,nh,T,hd,device=x.device,dtype=q.dtype)
        for l in range(Wg):
            y=y+at[...,l:l+1]*vp[:,:,l:l+T,:]
        return self.proj(y.transpose(1,2).reshape(B,T,C))

def bench(name,m,iters=10):
    m=m.to(dev); x=torch.randn(B,T,128,device=dev); opt=torch.optim.AdamW(m.parameters(),lr=1e-3)
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16): y=m(x)
        y.float().square().mean().backward(); opt.step()
    for _ in range(3): step()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter()
    for _ in range(iters): step()
    torch.cuda.synchronize(); dt=(time.perf_counter()-t0)/iters
    print(f"{name:28s} {dt*1000:8.2f} ms peak={torch.cuda.max_memory_allocated()/2**20:6.0f} MiB")

bench("local bmm", LocalBMM())
bench("local lag", LocalLag())
import torch, torch.nn as nn, torch.nn.functional as F, time
dev="cuda"; B,T=16,640; torch.set_float32_matmul_precision("high")

class LocalSliding(nn.Module):
    def __init__(self,d=128,nh=4,g=5,W=2):
        super().__init__(); self.d,self.nh,self.hd,self.g,self.W=d,nh,d//nh,g,W
        self.qkv=nn.Linear(d,3*d,bias=False); self.proj=nn.Linear(d,d,bias=False)
        self.cache={}
    def mask(self,T,device):
        if T in self.cache: return self.cache[T]
        g,W=self.g,self.W; Wg=W*g
        t=torch.arange(T,device=device)[:,None]; p=torch.arange(Wg,device=device)[None,:]
        keypos=t-(Wg-1)+p
        i=(t%g)
        m=(keypos>=0)&(p>=g-1-i)
        self.cache[T]=m
        return m
    def forward(self,x):
        B,T,C=x.shape; g,W,nh,hd=self.g,self.W,self.nh,self.hd; Wg=W*g
        q,k,v=self.qkv(x).split(C,2)
        q=q.view(B,T,nh,hd).transpose(1,2); k=k.view(B,T,nh,hd).transpose(1,2); v=v.view(B,T,nh,hd).transpose(1,2)
        kp=F.pad(k,(0,0,Wg-1,0)); vp=F.pad(v,(0,0,Wg-1,0))
        kw=kp.unfold(2,Wg,1).permute(0,1,2,4,3)  # B,nh,T,Wg,hd
        vw=vp.unfold(2,Wg,1).permute(0,1,2,4,3)
        sc=(q.unsqueeze(3)*kw).sum(-1)*(hd**-0.5)
        sc=sc.masked_fill(~self.mask(T,x.device),torch.finfo(sc.dtype).min)
        at=torch.softmax(sc,-1)
        y=(at.unsqueeze(-1)*vw).sum(3)
        return self.proj(y.transpose(1,2).reshape(B,T,C))

class GHAFast(nn.Module):
    def __init__(self,d=128,nh=4,g=5,W=2,coarse="summary"):
        super().__init__(); self.d,self.nh,self.hd,self.g,self.W=d,nh,d//nh,g,W; self.coarse=coarse
        self.qkv=nn.Linear(d,3*d,bias=False); self.proj=nn.Linear(d,d,bias=False)
        self.pool=nn.Parameter(torch.zeros(nh,g)); self.nk=nn.Parameter(torch.zeros(nh,1,self.hd)); self.nv=nn.Parameter(torch.zeros(nh,1,self.hd))
        if coarse=="summary": self.qkv_s=nn.Linear(d,3*d,bias=False)
        self.cache={}
    def mask(self,T,device):
        if T in self.cache: return self.cache[T]
        g,W=self.g,self.W; Wg=W*g
        t=torch.arange(T,device=device)[:,None]; p=torch.arange(Wg,device=device)[None,:]
        m=((t-(Wg-1)+p)>=0)&(p>=g-1-(t%g))
        ng=T//g
        cm=torch.cat([torch.ones(T,1,dtype=torch.bool,device=device),torch.arange(ng,device=device)[None,:]<(t//g)],1)[None,None]
        self.cache[T]=(m,cm); return m,cm
    def forward(self,x):
        B,T,C=x.shape; g,W,nh,hd=self.g,self.W,self.nh,self.hd; Wg=W*g; ng=T//g
        lm,cm=self.mask(T,x.device)
        q,k,v=self.qkv(x).split(C,2)
        q=q.view(B,T,nh,hd); k=k.view(B,T,nh,hd); v=v.view(B,T,nh,hd)
        kg=k.view(B,ng,g,nh,hd); vg=v.view(B,ng,g,nh,hd)
        w=torch.softmax(self.pool,-1); wv=w.t().view(1,1,g,nh,1)
        ks=(kg*wv).sum(2); vs=(vg*wv).sum(2)  # B,ng,nh,hd
        if self.coarse=="summary":
            qs,ks2,vs2=self.qkv_s(ks.reshape(B,ng,C)).split(C,2)
            qs=qs.view(B,ng,nh,hd).transpose(1,2); ks2=ks2.view(B,ng,nh,hd).transpose(1,2); vs2=vs2.view(B,ng,nh,hd).transpose(1,2)
            ctx=F.scaled_dot_product_attention(qs,ks2,vs2,is_causal=True).transpose(1,2).reshape(B,ng,C)
            yc=ctx.repeat_interleave(g,dim=1)
        else:
            ks=ks.transpose(1,2); vs=vs.transpose(1,2)
            ks=torch.cat([self.nk.unsqueeze(0).expand(B,-1,-1,-1),ks],2); vs=torch.cat([self.nv.unsqueeze(0).expand(B,-1,-1,-1),vs],2)
            yc=F.scaled_dot_product_attention(q.transpose(1,2),ks,vs,attn_mask=cm).transpose(1,2).reshape(B,T,C)
        # local
        qh=q.transpose(1,2); kh=k.transpose(1,2); vh=v.transpose(1,2)
        kp=F.pad(kh,(0,0,Wg-1,0)); vp=F.pad(vh,(0,0,Wg-1,0))
        kw=kp.unfold(2,Wg,1).permute(0,1,2,4,3); vw=vp.unfold(2,Wg,1).permute(0,1,2,4,3)
        sc=(qh.unsqueeze(3)*kw).sum(-1)*(hd**-0.5)
        sc=sc.masked_fill(~lm,torch.finfo(sc.dtype).min)
        at=torch.softmax(sc,-1)
        yl=(at.unsqueeze(-1)*vw).sum(3)
        yl=yl.transpose(1,2).reshape(B,T,C)
        return self.proj(yc+yl)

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
    print(f"{name:30s} {dt*1000:8.2f} ms peak={torch.cuda.max_memory_allocated()/2**20:6.0f} MiB")

bench("local sliding", LocalSliding())
bench("GHA summary+sliding", GHAFast(coarse="summary"))
bench("GHA tokensum+sliding", GHAFast(coarse="token"))

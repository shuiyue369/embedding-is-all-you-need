import torch, torch.nn as nn, torch.nn.functional as F, time
dev="cuda"; B,T=16,640; torch.set_float32_matmul_precision("high")

class SummaryCoarse(nn.Module):
    """Pool groups, summaries attend causally to earlier summaries, broadcast."""
    def __init__(self,d=128,nh=4,g=5):
        super().__init__(); self.d,self.nh,self.hd,self.g=d,nh,d//nh,g
        self.qkv=nn.Linear(d,3*d,bias=False); self.proj=nn.Linear(d,d,bias=False)
        self.pool=nn.Parameter(torch.zeros(nh,g))
        self.qkv_s=nn.Linear(d,3*d,bias=False)  # separate summaries qkv? use same?
    def forward(self,x):
        B,T,C=x.shape; g,nh,hd=self.g,self.nh,self.hd; ng=T//g
        q,k,v=self.qkv(x).split(C,2)
        q=q.view(B,T,nh,hd); k=k.view(B,T,nh,hd); v=v.view(B,T,nh,hd)
        kg=k.view(B,ng,g,nh,hd); vg=v.view(B,ng,g,nh,hd)
        w=torch.softmax(self.pool,-1); wv=w.t().view(1,1,g,nh,1)
        ks=(kg*wv).sum(2); vs=(vg*wv).sum(2)  # B,ng,nh,hd
        qs,ks2,vs2=self.qkv_s(ks.reshape(B,ng,C)).split(C,2)
        qs=qs.view(B,ng,nh,hd).transpose(1,2); ks2=ks2.view(B,ng,nh,hd).transpose(1,2); vs2=vs2.view(B,ng,nh,hd).transpose(1,2)
        cs=F.scaled_dot_product_attention(qs,ks2,vs2,is_causal=True)  # B,nh,ng,hd
        cs=cs.transpose(1,2).reshape(B,ng,C)  # per-group context
        ctx=cs.repeat_interleave(g,dim=1)  # B,T,C
        # local: tokens attend current+prev group
        qg=q.view(B,ng,g,nh,hd).permute(0,1,3,2,4)
        kp=F.pad(k,(0,0,0,0,g,0)); vp=F.pad(v,(0,0,0,0,g,0))
        kw=kp.unfold(1,2*g,g).permute(0,1,2,4,3); vw=vp.unfold(1,2*g,g).permute(0,1,2,4,3)
        lm=torch.zeros(ng,g,2*g,dtype=torch.bool,device=x.device)
        for j in range(ng):
            if j>0: lm[j,:,0:g]=True
            lm[j,:,g:2*g]=torch.tril(torch.ones(g,g,dtype=torch.bool,device=x.device))
        lm=lm.view(1,ng,1,g,2*g)
        yl=F.scaled_dot_product_attention(qg,kw,vw,attn_mask=lm)
        yl=yl.permute(0,1,3,2,4).reshape(B,T,C)
        return self.proj(yl+ctx)

class LocalOnly(nn.Module):
    def __init__(self,d=128,nh=4,g=5):
        super().__init__(); self.d,self.nh,self.hd,self.g=d,nh,d//nh,g
        self.qkv=nn.Linear(d,3*d,bias=False); self.proj=nn.Linear(d,d,bias=False)
    def forward(self,x):
        B,T,C=x.shape; g,nh,hd=self.g,self.nh,self.hd; ng=T//g
        q,k,v=self.qkv(x).split(C,2)
        q=q.view(B,T,nh,hd); k=k.view(B,T,nh,hd); v=v.view(B,T,nh,hd)
        qg=q.view(B,ng,g,nh,hd).permute(0,1,3,2,4)
        kp=F.pad(k,(0,0,0,0,g,0)); vp=F.pad(v,(0,0,0,0,g,0))
        kw=kp.unfold(1,2*g,g).permute(0,1,2,4,3); vw=vp.unfold(1,2*g,g).permute(0,1,2,4,3)
        lm=torch.zeros(ng,g,2*g,dtype=torch.bool,device=x.device)
        for j in range(ng):
            if j>0: lm[j,:,0:g]=True
            lm[j,:,g:2*g]=torch.tril(torch.ones(g,g,dtype=torch.bool,device=x.device))
        lm=lm.view(1,ng,1,g,2*g)
        y=F.scaled_dot_product_attention(qg,kw,vw,attn_mask=lm)
        return self.proj(y.permute(0,1,3,2,4).reshape(B,T,C))

class SummaryOnly(nn.Module):
    def __init__(self,d=128,nh=4,g=5):
        super().__init__(); self.d,self.nh,self.hd,self.g=d,nh,d//nh,g
        self.qkv=nn.Linear(d,3*d,bias=False); self.proj=nn.Linear(d,d,bias=False)
        self.pool=nn.Parameter(torch.zeros(nh,g)); self.qkv_s=nn.Linear(d,3*d,bias=False)
    def forward(self,x):
        B,T,C=x.shape; g,nh,hd=self.g,self.nh,self.hd; ng=T//g
        q,k,v=self.qkv(x).split(C,2); k=k.view(B,ng,g,nh,hd); v=v.view(B,ng,g,nh,hd)
        w=torch.softmax(self.pool,-1); wv=w.t().view(1,1,g,nh,1)
        ks=(k*wv).sum(2); vs=(v*wv).sum(2)
        qs,ks2,vs2=self.qkv_s(ks.reshape(B,ng,C)).split(C,2)
        qs=qs.view(B,ng,nh,hd).transpose(1,2); ks2=ks2.view(B,ng,nh,hd).transpose(1,2); vs2=vs2.view(B,ng,nh,hd).transpose(1,2)
        cs=F.scaled_dot_product_attention(qs,ks2,vs2,is_causal=True).transpose(1,2).reshape(B,ng,C)
        return self.proj(cs.repeat_interleave(g,dim=1))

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
    print(f"{name:24s} {dt*1000:8.2f} ms peak={torch.cuda.max_memory_allocated()/2**20:6.0f} MiB")

bench("local only", LocalOnly())
bench("summary only", SummaryOnly())
bench("summary+local", SummaryCoarse())

# flex attention availability
try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    print("flex import OK")
    import torch._dynamo
    def f(q,k,v): return flex_attention(q,k,v)
    cf=torch.compile(f, fullgraph=False)
    q=torch.randn(2,4,128,32,device=dev,dtype=torch.bfloat16,requires_grad=True)
    k=torch.randn(2,4,128,32,device=dev,dtype=torch.bfloat16,requires_grad=True)
    v=torch.randn(2,4,128,32,device=dev,dtype=torch.bfloat16,requires_grad=True)
    out=cf(q,k,v); out.float().square().mean().backward()
    print("flex compile OK", out.shape)
except Exception as e:
    print("flex FAILED:", type(e).__name__, str(e)[:500])
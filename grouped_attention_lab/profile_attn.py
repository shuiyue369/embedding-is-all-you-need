import time, torch, torch.nn as nn, torch.nn.functional as F
import sys
sys.path.insert(0, r"C:\Users\34318\Desktop\embedding is all you need\grouped_attention_lab")
from model import GPT, build_layer_types, GroupedHierarchicalAttention, CausalSelfAttention

dev = "cuda"; B, T = 16, 640
torch.set_float32_matmul_precision("high")

class ManualGHA(nn.Module):
    def __init__(self, d=128, nh=4, g=5, W=2):
        super().__init__()
        self.d, self.nh, self.hd, self.g, self.W = d, nh, d//nh, g, W
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.pool_logits = nn.Parameter(torch.zeros(nh, g))
        self.null_k = nn.Parameter(torch.zeros(nh, 1, self.hd))
        self.null_v = nn.Parameter(torch.zeros(nh, 1, self.hd))
        self.cache = {}
    def masks(self, T, device):
        if T in self.cache: return self.cache[T]
        g, W, ng = self.g, self.W, T//self.g
        qg = torch.arange(T, device=device)//g
        cm = torch.cat([torch.ones(T,1,dtype=torch.bool,device=device),
                        torch.arange(ng,device=device)[None,:] < qg[:,None]], 1)[None,None]
        lm = torch.zeros(ng, g, W*g, dtype=torch.bool, device=device)
        for j in range(ng):
            for t in range(W):
                sg = j-(W-1)+t
                if sg < 0: continue
                base = t*g
                if t == W-1:
                    lm[j,:,base:base+g] = torch.tril(torch.ones(g,g,dtype=torch.bool,device=device))
                else:
                    lm[j,:,base:base+g] = True
        lm = lm.view(1,ng,1,g,W*g)
        self.cache[T] = (cm, lm)
        return cm, lm
    def forward(self, x):
        B,T,C = x.shape; g,W,nh,hd = self.g,self.W,self.nh,self.hd; ng=T//g
        q,k,v = self.qkv(x).split(C, 2)
        q = q.view(B,T,nh,hd); k = k.view(B,T,nh,hd); v = v.view(B,T,nh,hd)
        cm, lm = self.masks(T, x.device)
        qg = q.view(B,ng,g,nh,hd).permute(0,1,3,2,4)
        kp = F.pad(k, (0,0,0,0,(W-1)*g,0)); vp = F.pad(v, (0,0,0,0,(W-1)*g,0))
        kw = kp.unfold(1, W*g, g).permute(0,1,4,2,3).permute(0,1,3,2,4)
        vw = vp.unfold(1, W*g, g).permute(0,1,4,2,3).permute(0,1,3,2,4)
        sc = torch.matmul(qg, kw.transpose(-1,-2)) * (hd**-0.5)
        sc = sc.masked_fill(~lm, torch.finfo(sc.dtype).min)
        at = torch.softmax(sc, -1)
        yl = torch.matmul(at, vw).permute(0,1,3,2,4).reshape(B,T,C)
        kg = k.view(B,ng,g,nh,hd); vg = v.view(B,ng,g,nh,hd)
        w = torch.softmax(self.pool_logits, -1); wv = w.t().view(1,1,g,nh,1)
        ks = (kg*wv).sum(2).transpose(1,2); vs = (vg*wv).sum(2).transpose(1,2)
        ks = torch.cat([self.null_k.unsqueeze(0).expand(B,-1,-1,-1), ks], 2)
        vs = torch.cat([self.null_v.unsqueeze(0).expand(B,-1,-1,-1), vs], 2)
        qc = q.transpose(1,2)
        sc = torch.matmul(qc, ks.transpose(-1,-2)) * (hd**-0.5)
        sc = sc.masked_fill(~cm, torch.finfo(sc.dtype).min)
        at = torch.softmax(sc, -1)
        yc = torch.matmul(at, vs).transpose(1,2).reshape(B,T,C)
        return self.proj(yc + yl)

def bench_module(name, m, amp=True, iters=10):
    m = m.to(dev)
    x = torch.randn(B, T, 128, device=dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            y = m(x)
        y.float().square().mean().backward()
        opt.step()
    for _ in range(3): step()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter()
    for _ in range(iters): step()
    torch.cuda.synchronize(); dt=(time.perf_counter()-t0)/iters
    print(f"{name:28s} amp={amp} {dt*1000:8.2f} ms  peak={torch.cuda.max_memory_allocated()/2**20:7.0f} MiB")

for amp in (True, False):
    bench_module("full attn", CausalSelfAttention(128,4), amp)
    bench_module("GHA sdpa", GroupedHierarchicalAttention(128,4,5,2), amp)
    bench_module("GHA manual", ManualGHA(128,4,5,2), amp)
    bench_module("GHA manual coarse-only", ManualGHA(128,4,5,0), amp)

# full model with attention disabled to see non-attention cost
class NoAttn(nn.Module):
    def __init__(self, d): super().__init__(); self.qkv=nn.Linear(d,3*d,bias=False); self.proj=nn.Linear(d,d,bias=False)
    def forward(self,x): return self.proj(self.qkv(x).split(x.shape[-1],2)[0])
m = GPT(65,128,6,4,seq_len=T).to(dev)
for blk in m.blocks: blk.attn = NoAttn(128)
x = torch.randint(0,65,(B,T),device=dev); y = torch.randint(0,65,(B,T),device=dev)
opt = m.configure_optimizers(1e-3,0.01)
def step():
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = m(x,y)
    loss.backward(); opt.step()
for _ in range(3): step()
torch.cuda.synchronize(); t0=time.perf_counter()
for _ in range(10): step()
torch.cuda.synchronize(); print(f"no-attn full model           {(time.perf_counter()-t0)/10*1000:8.2f} ms")

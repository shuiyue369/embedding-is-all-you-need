
import sys, os, time, torch
sys.path.insert(0, r'C:\Users\34318\Desktop\embedding is all you need\nanogpt_shakespeare')
import model
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision('high')
dev='cuda'; B=16; T=256
kw=dict(n_layer=4,n_head=4,n_embd=128,block_size=256,vocab_size=65)
x=torch.randint(0,65,(B,T),device=dev); y=torch.randint(0,65,(B,T),device=dev)

def bench(mode, n=10):
    torch.manual_seed(1337)
    m=model.GPT(model.GPTConfig(self_obs=mode,**kw)).to(dev); m.train()
    opt=torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            _, loss = m(x,y)
        loss.backward(); opt.step()
    torch.cuda.synchronize(); t=time.time()
    for _ in range(n):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            _, loss = m(x,y)
        loss.backward(); opt.step()
    torch.cuda.synchronize(); dt=(time.time()-t)/n
    print('%-6s %7.2f ms/iter | %8.0f tok/s | peak %.2f GB | loss %.4f' % (
        mode, dt*1000, B*T/dt, torch.cuda.max_memory_allocated()/2**30, loss.item()), flush=True)
    del m,opt; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

bench('none'); bench('diag')

# dummy per-pair MLP on one chunk: (B,H,C,N,6) -> 16 -> 1
C=64; F=6; H=16
feat=torch.randn(B,4,C,T,F,device=dev,requires_grad=True)
w1=torch.randn(F+4,H,device=dev,requires_grad=True)*0.1
b1=torch.zeros(H,device=dev,requires_grad=True)
w2=torch.zeros(H,1,device=dev,requires_grad=True)
b2=torch.zeros(1,device=dev,requires_grad=True)
emb=torch.zeros(4,4,device=dev,requires_grad=True)

def mlp():
    e=emb.view(1,1,1,1,4).expand(B,4,C,T,4)
    xx=torch.cat([feat,e],dim=-1)
    h=torch.nn.functional.silu(xx@w1+b1)
    return (h@w2+b2).sum()

mlp(); torch.cuda.synchronize(); t=time.time()
for _ in range(10):
    mlp().backward()
    for p in (w1,b1,w2,b2,emb): p.grad=None
torch.cuda.synchronize(); dt=(time.time()-t)/10
print('dummy MLP one chunk: %.2f ms | peak %.2f GB | pairs %d' % (dt*1000, torch.cuda.max_memory_allocated()/2**30, B*4*C*T), flush=True)

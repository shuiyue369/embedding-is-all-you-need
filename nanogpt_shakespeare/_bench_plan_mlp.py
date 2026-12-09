
import torch, time
torch.backends.cuda.matmul.allow_tf32 = True
dev='cuda'; B=16; T=256; C=64; F=6; H=16
feat=torch.randn(B,4,C,T,F,device=dev,requires_grad=True)
w1=torch.randn(F+4,H,device=dev,requires_grad=True)*0.1
b1=torch.zeros(H,device=dev,requires_grad=True)
w2=torch.zeros(H,1,device=dev,requires_grad=True)
b2=torch.zeros(1,device=dev,requires_grad=True)
emb=torch.zeros(4,4,device=dev,requires_grad=True)

def mlp():
    e=emb.view(1,4,1,1,4).expand(B,4,C,T,4)
    xx=torch.cat([feat,e],dim=-1)
    h=torch.nn.functional.silu(xx@w1+b1)
    return (h@w2+b2).sum()

for _ in range(3):
    mlp().backward()
    for p in (w1,b1,w2,b2,emb): p.grad=None
torch.cuda.synchronize(); t=time.time()
for _ in range(10):
    mlp().backward()
    for p in (w1,b1,w2,b2,emb): p.grad=None
torch.cuda.synchronize(); dt=(time.time()-t)/10
print('dummy MLP one chunk: %.2f ms | peak %.2f GB | pairs %d' % (dt*1000, torch.cuda.max_memory_allocated()/2**30, B*4*C*T), flush=True)

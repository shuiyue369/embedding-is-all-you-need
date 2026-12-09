
import torch, time, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as new
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')
dev='cuda'
kw=dict(n_layer=4,n_head=4,n_embd=128,block_size=256,vocab_size=65)
xb=torch.randint(0,65,(64,256),device=dev); yb=torch.randint(0,65,(64,256),device=dev)

def run(label, **flags):
    torch.manual_seed(1337)
    m=new.GPT(new.GPTConfig(**kw, **flags)).to(dev); m.train()
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            _,loss=m(xb,yb)
        loss.backward(); opt.step()
    torch.cuda.synchronize(); t=time.time()
    n=8
    for _ in range(n):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            _,loss=m(xb,yb)
        loss.backward(); opt.step()
    torch.cuda.synchronize(); dt=(time.time()-t)/n
    print('%-34s %7.0f tok/s | %6.1f ms/it | peak %.2f GB | loss %.4f'%(label,64*256/dt,dt*1000,torch.cuda.max_memory_allocated()/2**30,loss.item()), flush=True)
    del m,opt; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

run('baseline (SDPA)', self_obs='none')
run('diag', self_obs='diag')
run('ctrl_temp', self_obs='ctrl_temp')
run('temp fp32 stats att', self_obs='temp')
run('temp bf16 stats att', self_obs='temp', so_stats_bf16=True)
run('temp bf16 stats detach', self_obs='temp', so_stats_bf16=True, so_detach_stats=True)
run('temp fp32 stats detach', self_obs='temp', so_detach_stats=True)
run('full bf16 stats detach', self_obs='full', so_stats_bf16=True, so_detach_stats=True)
run('ctrl_rand bf16 detach', self_obs='ctrl_rand', so_stats_bf16=True, so_detach_stats=True)

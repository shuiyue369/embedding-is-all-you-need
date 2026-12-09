import time, torch, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT, build_layer_types
dev="cuda"; T,B=640,16; torch.set_float32_matmul_precision("high")
for W in (0,1,2,3):
    torch.manual_seed(0)
    m=GPT(65,128,6,4,seq_len=T,layer_types=build_layer_types(6,"gha"),group_size=5,local_groups=W,coarse_mode="summary").to(dev)
    x=torch.randint(0,65,(B,T),device=dev); y=torch.randint(0,65,(B,T),device=dev)
    opt=m.configure_optimizers(1e-3,0.01)
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16): _,loss=m(x,y)
        loss.backward(); opt.step()
    for _ in range(3): step()
    torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(10): step()
    torch.cuda.synchronize(); ms=(time.perf_counter()-t0)/10*1000
    print(f"W={W} step={ms:.2f}ms pairs={m.attention_pairs(T)} flops/tok={m.flops_per_token(T)/1e6:.3f}M", flush=True)

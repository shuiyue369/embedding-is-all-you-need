import time, torch, sys
sys.path.insert(0, r"C:\Users\34318\Desktop\embedding is all you need\grouped_attention_lab")
from model import GPT, build_layer_types
dev="cuda"; torch.set_float32_matmul_precision("high")

def check(name, **kw):
    m=GPT(65,128,6,4,seq_len=40,**kw).to(dev).eval()
    x=torch.randint(0,65,(2,40),device=dev); y=torch.randint(0,65,(2,40),device=dev)
    with torch.no_grad():
        _,loss=m(x,y); l1,_=m(x)
        x2=x.clone(); x2[:,-1]=(x2[:,-1]+1)%65; l2,_=m(x2)
        leak=(l1[:,:-1]-l2[:,:-1]).abs().max().item()
    print(f"{name:24s} params={m.num_params():8d} loss={loss.item():.3f} leak={leak:.1e} pairs40={m.attention_pairs(40)} flops/tok40={m.flops_per_token(40):.0f}")

for name,kw in [
    ("full",dict(layer_types=build_layer_types(6,"full"))),
    ("token w2",dict(layer_types=build_layer_types(6,"gha"),coarse_mode="token",local_groups=2)),
    ("summary w2",dict(layer_types=build_layer_types(6,"gha"),coarse_mode="summary",local_groups=2)),
    ("token w1",dict(layer_types=build_layer_types(6,"gha"),coarse_mode="token",local_groups=1)),
    ("token w3",dict(layer_types=build_layer_types(6,"gha"),coarse_mode="token",local_groups=3)),
    ("token w0",dict(layer_types=build_layer_types(6,"gha"),coarse_mode="token",local_groups=0)),
    ("summary w0",dict(layer_types=build_layer_types(6,"gha"),coarse_mode="summary",local_groups=0)),
    ("alternate",dict(layer_types=build_layer_types(6,"alternate"),coarse_mode="token",local_groups=2)),
]: check(name,**kw)

def bench(tag, layer_types, coarse, T, B, iters=10):
    torch.manual_seed(0)
    m=GPT(65,128,6,4,seq_len=T,layer_types=layer_types,group_size=5,local_groups=2,coarse_mode=coarse).to(dev)
    x=torch.randint(0,65,(B,T),device=dev); y=torch.randint(0,65,(B,T),device=dev)
    opt=m.configure_optimizers(1e-3,0.01)
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16): _,loss=m(x,y)
        loss.backward(); opt.step()
    for _ in range(3): step()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter()
    for _ in range(iters): step()
    torch.cuda.synchronize(); dt=(time.perf_counter()-t0)/iters
    mem=torch.cuda.max_memory_allocated()/2**20
    print(f"T={T:5d} B={B:2d} {tag:10s} {dt*1000:7.2f} ms  {B*T/dt:8.0f} tok/s  peak={mem:6.0f} MiB  flops/tok={m.flops_per_token(T)/1e6:.3f}M  pairs={m.attention_pairs(T)/1e6:.3f}M")

for T,B in [(640,16),(960,8),(1280,8),(1920,4)]:
    for tag,lt,cm in [("full",build_layer_types(6,"full"),"token"),("gha-token",build_layer_types(6,"gha"),"token"),("gha-summary",build_layer_types(6,"gha"),"summary"),("alternate",build_layer_types(6,"alternate"),"token")]:
        bench(tag,lt,cm,T,B)
d=128; V=65; L=6; g=5

def local_pairs(T,W):
    ng=T//g
    return ng*g*(g+1)//2 + g*g*sum(min(W-1,j) for j in range(ng))

def total_pairs(T,mode,W,layers="all"):
    ng=T//g
    if mode=="full":
        p=T*(T+1)//2
        return L*p
    if mode=="token": c=T*(ng+1)//2
    else: c=ng*(ng+1)//2
    p=c+local_pairs(T,W)
    if layers=="alt": return 3*T*(T+1)//2 + 3*p
    return L*p

for T in (640,1920,3840):
    print(f"\nT={T}")
    base=total_pairs(T,"full",0)
    lin=L*24*d*d + 2*d*V
    base_total=4*d*base/T+lin
    for name,mode,W,lay in [("full","full",0,"all"),("tok_w2","token",2,"all"),("sum_w2","summary",2,"all"),("sum_w0","summary",0,"all"),("sum_w1","summary",1,"all"),("tok_w3","token",3,"all"),("alt_w2","summary",2,"alt")]:
        P=total_pairs(T,mode,W,lay)
        attn=4*d*P/T
        total=attn+lin
        print(f"{name:8s} P={P:10d} P/tok={P/T:8.1f} attn/tok={attn/1e3:8.1f}k total={total/1e6:6.3f}M attn%={100*attn/total:5.1f}% P_vs_full={100*P/base:5.1f}% flops_vs_full={100*total/base_total:5.1f}%")

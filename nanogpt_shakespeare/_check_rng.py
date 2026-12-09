
import torch, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_reference as ref
import model as new
kw=dict(n_layer=4,n_head=4,n_embd=128,block_size=256,vocab_size=65)
torch.manual_seed(1337); m1=ref.GPT(ref.GPTConfig(**kw)); s1=torch.get_rng_state().clone()
torch.manual_seed(1337); m2=new.GPT(new.GPTConfig(self_obs='temp', **kw)); s2=torch.get_rng_state().clone()
print('rng state equal:', torch.equal(s1,s2))
torch.set_rng_state(s1); b1=torch.randint(1000000,(64,))
torch.set_rng_state(s2); b2=torch.randint(1000000,(64,))
print('first batch indices equal:', torch.equal(b1,b2))

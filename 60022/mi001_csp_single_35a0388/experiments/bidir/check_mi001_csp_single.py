import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS"): os.environ[k]="1"
import torch
from experiments.bidir import mi001_csp_single_train as p, mi001_csp_single_loss as s, mi001_csp_mutual as m, mi001_csp_mutual_train as orig
torch.set_num_threads(1)
assert len(p.jobs())==486 and len({str(j) for j in p.jobs()})==486
for j in [p.jobs()[0],p.jobs()[-1]]:
    b=dict(arm="B",model=j["big"],subject=j["subject"],seed=j["seed"])
    assert orig.valid(b),b
torch.manual_seed(123)
l=torch.randn(5,2,requires_grad=True); c=torch.randn(5,8,requires_grad=True)
dl=torch.randn(5,2); dc=torch.randn(5,8); t=torch.randn(5,8); y=torch.tensor([0,1,0,1,0])
kw=dict(big_logits=dl,small_logits=l,big_csp=dc,small_csp=c,target=t,labels=y,big_snapshot=(dl,dc),small_snapshot=(l.detach(),c.detach()),epoch=10)
_,full,_=m.mutual_losses("C",**kw)
_,x,_=s.single_losses("X",**kw)
_,z,_=s.single_losses("Y",**kw)
base=torch.nn.functional.cross_entropy(l,y)+m.CSP_WEIGHT*torch.nn.functional.mse_loss(c,t)
torch.testing.assert_close(x+z-base,full)
g=torch.autograd.grad(x+z-base,(l,c),retain_graph=True)
h=torch.autograd.grad(full,(l,c))
for a,b in zip(g,h): torch.testing.assert_close(a,b)
print("PREFLIGHT PASS 486 jobs, original B identities, additive loss and gradients",flush=True)

import numpy as np, torch
from experiments.bidir import csp_all45_train as p, mi001_csp_probe as orig
rng=np.random.default_rng(41)
for c,k,dim in [(22,2,8),(3,2,4),(22,4,32)]:
    x=rng.normal(size=(48,c,1000)); y=np.arange(48)%k
    t=p.targets(x,y); assert t.shape==(48,dim) and np.isfinite(t).all()
    if c==22 and k==2:
      bands=orig.filtered(x,250); a,_,_=orig.csp_targets(bands,bands,y)
      np.testing.assert_allclose(t,(a-a.mean(0))/a.std(0),atol=1e-5)
    logits=torch.randn(48,k,requires_grad=True); pred=torch.randn(48,dim,requires_grad=True)
    target=torch.tensor(t); yy=torch.tensor(y); snap=(logits.detach()+1,pred.detach()+.2)
    q,base=p.quality(logits,pred,target,yy); w=p.weights(q,q,base);assert torch.count_nonzero(w)==0
    w=torch.ones(48,3); wc=w.clone();wc[:,1:]=0; wp=w.clone();wp[:,0]=0
    torch.testing.assert_close(p.transfer(logits,pred,snap,w),p.transfer(logits,pred,snap,wc)+p.transfer(logits,pred,snap,wp))
    p.transfer(logits,pred,snap,w).backward()
    assert logits.grad is not None and pred.grad is not None
    print("PASS",c,k,dim,flush=True)
jobs=p.jobs();assert len(jobs)==4788 and len({p.key(j) for j in jobs})==4788
fz=p.frozen()
for ds in p.DATA:
  for s in range(p.base.DATASETS[ds]):
   for z in p.SEEDS:
    for n in p.BIG+p.SMALL:
      r=p.ref(fz,ds,s,z,n)
      assert r["parameters"]["epochs"]==100
      assert r["parameters"]["seeds"]==list(p.SEEDS)
print("PREFLIGHT PASS",len(jobs),flush=True)


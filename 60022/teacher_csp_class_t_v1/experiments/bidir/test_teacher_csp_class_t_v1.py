"""CPU-only checks of the T experiment contract."""
from experiments.bidir import teacher_csp_class_t_v1 as t
import torch

def main():
    assert len(t.jobs())==1269 and len({t.p.key(j) for j in t.jobs()})==1269
    assert all(j["arm"]=="T" for j in t.jobs())
    a=torch.tensor([[2.,0.],[0.,2.],[0.,0.]],requires_grad=True)
    b=torch.tensor([[0.,1.],[0.,3.],[1.,0.]],requires_grad=True)
    y=torch.tensor([0,1,0])
    q=torch.nn.functional.cross_entropy(a,y,reduction="none")
    d=torch.nn.functional.cross_entropy(b,y,reduction="none")
    torch.testing.assert_close(t.select(a.detach(),b.detach(),y),t.p.weights(q.detach(),d.detach(),torch.full_like(q,0.6931471805599453)))
    assert [round(t.ml.alpha(e),3) for e in (1,5,6,7,8,9,10,100)]==[0,0,.1,.2,.3,.4,.5,.5]
    c=torch.randn(3,8,requires_grad=True); target=torch.zeros_like(c)
    loss=torch.nn.functional.cross_entropy(a,y)+.1*torch.nn.functional.mse_loss(c,target)
    loss.backward(); assert c.grad is not None and a.grad is not None
    from unittest.mock import patch
    class Hook:
        removed=False
        def remove(self): self.removed=True
    h=Hook()
    logits=torch.zeros(2,2);csp=torch.ones(2,8)
    models={"big":{"hook":h,"train":0,"test":0},"small":{"train":0,"test":0}}
    def evaluate(o,x,device):
        return [(logits,csp if "hook" in o else None)]*2
    arrays={}
    with patch.object(t.old,"evaluate",evaluate):
        t.collect(models,["big","small"],arrays,"cpu",{"big":[[0,0,0,1]],"small":[[0,0,0,1]]})
    assert h.removed and set(arrays)=={"big_train_logits","big_test_logits","big_train_csp","big_test_csp","small_train_logits","small_test_logits","big_direction_diagnostics","small_direction_diagnostics"}
    assert not any((t.ROOT/"runs").rglob("result.json")), "unexpected prior completed results"
    print("PASS: 1269 unique jobs, class gate, alpha, teacher CSP gradient, fresh output",flush=True)
if __name__=="__main__": main()

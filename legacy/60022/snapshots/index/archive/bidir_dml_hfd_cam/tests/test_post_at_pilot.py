import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import random
import torch
from torch.nn import functional as F
from collab.post_at_pilot import (balanced_divergences,SymmetricPCGrad,class_attention_loss,
                                  temporal_features,AuxiliaryCAMs)
from experiments.bidir import post_at_pilot_protocol as protocol


def test_bd_kd_both_entropy_cases_and_receiving_gradient_isolation():
    t=torch.tensor([[4.,0.],[0.,0.]],requires_grad=True)
    s=torch.tensor([[0.,0.],[4.,0.]],requires_grad=True)
    (big,small),stats=balanced_divergences(t,s,2.,2.)
    lt,ls=F.log_softmax(t/2.,-1),F.log_softmax(s/2.,-1)
    f=(lt.exp()*(lt-ls)).sum(-1);r=(ls.exp()*(ls-lt)).sum(-1)
    expected=4.*((f[0]+2*r[0])+(2*f[1]+r[1]))/2
    torch.testing.assert_close(small,expected)
    torch.testing.assert_close(big,4.*f.mean())
    assert stats['forward_preferred_fraction']==.5
    own,peer=torch.autograd.grad(big,[t,s],allow_unused=True,retain_graph=True)
    assert own.abs().sum()>0 and peer is None
    own,peer=torch.autograd.grad(small,[s,t],allow_unused=True)
    assert own.abs().sum()>0 and peer is None


def test_pcgrad_conflict_projection_private_rng_and_resume():
    p=torch.nn.Parameter(torch.tensor([1.,2.]))
    g=SymmetricPCGrad([p],123)
    state=random.getstate()
    merged,used=g.project([p[0],-p[0]+p[1]])
    torch.testing.assert_close(merged,torch.tensor([.5,1.5]))
    assert random.getstate()==state
    checkpoint=g.state_dict()
    resumed=SymmetricPCGrad([p],1);resumed.load_state_dict(checkpoint)
    a,_=g.project([p.square().sum(),-p.sum(),p[0]*2])
    b,_=resumed.project([p.square().sum(),-p.sum(),p[0]*2])
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    g.assign(merged,used);torch.testing.assert_close(p.grad,merged)


def test_pcgrad_preserves_summed_nonconflicting_gradient_and_unused_parameter():
    p=torch.nn.Parameter(torch.tensor([1.,2.]));q=torch.nn.Parameter(torch.tensor(3.))
    g=SymmetricPCGrad([p,q],5)
    merged,used=g.project([p.sum(),p.square().sum()])
    g.assign(merged,used)
    torch.testing.assert_close(p.grad,torch.tensor([3.,5.]))
    assert q.grad is None


def test_cat_all_classes_normalization_and_peer_detach():
    a=torch.tensor([[[1.,2.,3.,4.],[4.,3.,2.,1.]]],requires_grad=True)
    b=torch.tensor([[[1.,2.,3.,4.],[1.,2.,3.,4.]]],requires_grad=True)
    loss=class_attention_loss(a,b,4)
    own,peer=torch.autograd.grad(loss,[a,b],allow_unused=True)
    assert own[0,1].abs().sum()>0 and peer is None
    torch.testing.assert_close(class_attention_loss(a,a.detach()*3,4),torch.tensor(0.),atol=1e-12,rtol=0)
    # The one-dimensional EEG loss exactly matches the official pool/normalize/MSE
    # on an equivalent [B,classes,1,time] representation.
    ref=F.mse_loss(F.normalize(a.unsqueeze(2),dim=(2,3)),F.normalize(b.unsqueeze(2),dim=(2,3)))
    torch.testing.assert_close(loss,ref)


def test_neurogpt_two_chunks_remain_one_trial_and_both_receive_gradients():
    x=torch.randn(6,27,40,requires_grad=True)
    value=temporal_features(x,'neurogpt',3)
    assert value.shape==(3,40,54)
    value.mean().backward()
    assert all(x.grad[i].abs().sum()>0 for i in range(6))


def test_scope_is_exactly_five_cases_four_conditions_and_three_seeds():
    c=protocol.settings();recipes={}
    for case in c['cases']:
        recipes[case['pair']+':'+case['dataset']]={'method':'dml_ds_at','at_weight':1.}
    jobs=protocol.make_jobs(c,dict(recipes=recipes))
    assert len(jobs)==528
    for condition in c['conditions']:
        assert sum(s['condition']==condition for s in jobs)==132
    assert {s['seed'] for s in jobs}=={666,667,668}
    assert all(s['phase']=='final' and s['epochs']==100 for s in jobs)

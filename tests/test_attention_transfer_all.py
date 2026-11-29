"""Attention views retain the full trial and the original AT objective."""
import torch
from torch import nn

from collab.attention_transfer_all import AttentionTransferAll, canonical_maps
from collab.cross_domain_features import AttentionDirection, CrossDomainFeatures


def test_cbramod_eegnet_views_exactly_match_the_existing_at():
    big=nn.Module();big.backbone=nn.Module();big.backbone.patch_embedding=nn.Identity()
    big.backbone.encoder=nn.Module();big.backbone.encoder.layers=nn.ModuleList(nn.Identity() for _ in range(8))
    small=nn.Module();small.batchnorm1=nn.Identity();small.pooling2=nn.Identity();small.pooling3=nn.Identity()
    old=CrossDomainFeatures(big,small,'at',16,666)
    before=torch.get_rng_state().clone();new=AttentionTransferAll(big,small,'cbramod','eegnet')
    assert torch.equal(before,torch.get_rng_state()) and not list(new.parameters())
    for layer in (big.backbone.patch_embedding,big.backbone.encoder.layers[3],big.backbone.encoder.layers[7]):
        layer(torch.randn(2,3,4,200,requires_grad=True))
    for layer,c,h,w in ((small.batchnorm1,8,3,1001),(small.pooling2,16,1,250),(small.pooling3,16,1,31)):
        layer(torch.randn(2,c,h,w,requires_grad=True))
    a=old.take();b=new.take(2)
    for first,second in zip(a,b):
        assert all(torch.equal(x,y) for x,y in zip(first,second))
    for i in range(2):assert torch.equal(old.directions[i](a[i],a[1-i])[0],new.directions[i](b[i],b[1-i])[0])
    old.close();new.close()


def test_neurogpt_chunks_are_joined_in_trial_order_not_mixed_across_subjects():
    x=torch.arange(24.).reshape(4,3,2)
    maps=canonical_maps('neurogpt',[x,x,x],2)
    assert maps[0].shape==(2,2,1,6)
    assert torch.equal(maps[0][0,0,0],torch.tensor([0.,2.,4.,6.,8.,10.]))
    assert torch.equal(maps[0][1,0,0],torch.tensor([12.,14.,16.,18.,20.,22.]))


def test_adfcnn_branches_keep_a_shared_full_trial_time_axis():
    a=torch.randn(2,3,5,20);b=torch.randn_like(a)
    c=torch.randn(2,3,1,6);d=torch.randn(2,3,1,4)
    fused=torch.cat((c,d),dim=-1)
    maps=canonical_maps('adfcnn',[a,b,c,d,fused],2)
    assert [x.shape for x in maps]==[(2,6,5,20),(2,6,1,4),(2,6,1,4)]
    assert torch.equal(maps[1],maps[2])


def test_bidirectional_at_has_no_peer_gradients_for_different_resolutions():
    own=[torch.randn(3,c,1,t,requires_grad=True) for c,t in ((128,61),(128,61),(128,61))]
    peer=[torch.randn(3,c,1,t,requires_grad=True) for c,t in ((128,1000),(64,1000),(64,8))]
    loss,_=AttentionDirection()(own,peer)
    gradients=torch.autograd.grad(loss,own+peer,allow_unused=True)
    assert all(g is not None and torch.isfinite(g).all() for g in gradients[:3])
    assert all(g is None for g in gradients[3:])

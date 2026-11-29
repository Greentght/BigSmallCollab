"""CPU checks of the actual two-band IFNet route; no model training or test selection."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'

import json
import numpy as np
import torch
from torch.nn import functional as F

import config
from collab.dml_ds_heads import build_heads
from experiments.bidir.nine_tuning_protocol import roots, settings, write_json
from models.ifnet.adapter import IFNetAdapter
from models.ifnet.ifnet import apply_filter_bank


def audit(channels=3, classes=2):
    torch.set_num_threads(1);torch.manual_seed(666)
    model_cfg=config.load_model_config('ifnet','BNCI2014004','fewshot')
    model_cfg.update(in_channels=channels,samples=1000)
    adapter=IFNetAdapter(device='cpu',**model_cfg)
    model=adapter.build(classes);heads=build_heads(model,'ifnet',classes)
    rng=np.random.RandomState(666)
    raw=rng.randn(4,channels,1000).astype(np.float32)
    x=adapter.preprocess(raw)
    assert x.shape==(4,2*channels,1000)
    assert model.radix==2 and model.stem.sconv.conv.groups==2 and len(model.stem.tconv)==2
    captured={};handles=[]
    for index,layer in enumerate(model.stem.tconv):
        def capture(_m,_x,output,index=index):captured[index]=output.detach().clone()
        handles.append(layer.register_forward_hook(capture))
    model.eval()
    with torch.no_grad():
        model(x);base=[captured[i] for i in range(2)]
        changes=[]
        for branch in range(2):
            changed=x.clone();changed[:,branch*channels:(branch+1)*channels]+=torch.randn_like(changed[:,:channels])*.1
            model(changed)
            own=float((captured[branch]-base[branch]).abs().max())
            peer=float((captured[1-branch]-base[1-branch]).abs().max())
            assert own>0 and peer==0
            changes.append({'changed_band':branch+1,'own_branch_max_change':own,'other_branch_max_change':peer})
    for h in handles:h.remove()
    model.train();logits=model(x);aux=heads(len(x));labels=torch.arange(len(x))%classes
    parameters=[model.stem.sconv.conv.weight]+[m.conv.weight for m in model.stem.tconv]
    gradients={}
    for name,z in [('main',logits),('ds1',aux[0]),('ds2',aux[1])]:
        g=torch.autograd.grad(F.cross_entropy(z,labels),parameters,retain_graph=True,allow_unused=True)
        spatial=[float(g[0][:64].norm()),float(g[0][64:].norm())]
        assert all(value>0 for value in spatial)
        temporal=[None if value is None else float(value.norm()) for value in g[1:]]
        if name=='ds1':assert temporal==[None,None]
        else:assert all(value is not None and value>0 for value in temporal)
        gradients[name]={'spatial_band_gradient_norms':spatial,'temporal_band_gradient_norms':temporal}
    heads.close()
    # Verify the order fed to grouped convolution: all native electrodes of band 1, then band 2.
    time=np.arange(1000)/250
    low=np.broadcast_to(np.sin(2*np.pi*7*time),(2,channels,1000)).copy()
    high=np.broadcast_to(np.sin(2*np.pi*25*time),(2,channels,1000)).copy()
    lo=apply_filter_bank(low);hi=apply_filter_bank(high)
    rms=lambda value:float(np.sqrt(np.mean(value[...,250:750]**2)))
    ratios=[rms(lo[:,:channels])/rms(lo[:,channels:]),rms(hi[:,channels:])/rms(hi[:,:channels])]
    assert min(ratios)>10
    return {'channels':channels,'classes':classes,'filter_bands_hz':[[4,16],[16,40]],
        'input_shape':list(x.shape),'radix':model.radix,'spatial_groups':model.stem.sconv.conv.groups,
        'temporal_kernels':[list(m.conv.kernel_size) for m in model.stem.tconv],
        'auxiliary_shapes':[list(z.shape) for z in aux], 'branch_isolation':changes,
        'filter_selectivity_amplitude_ratios':ratios,'gradients':gradients}


def main():
    _,report=roots(settings())
    result={'status':'passed','synthetic_only':True,'test_data_used':False,
            'cases':[audit(c,k) for c,k in [(3,2),(22,2),(22,4),(13,2),(16,2)]],
            'findings':['Both complete filter bands route to separate grouped convolutions.',
                        'Both DS heads update both spatial frequency groups.',
                        'DS1 precedes temporal convolutions; its temporal-convolution gradients are absent by graph construction.',
                        'DS2 precedes squared/log-power pooling; this is an architectural supervision mismatch hypothesis, not a wiring failure.']}
    write_json(report/'ifnet_branch_audit.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()

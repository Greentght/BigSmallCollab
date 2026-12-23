from pathlib import Path
import os,torch,json,numpy as np,sys
from experiments.bidir import fixed_fewshot as f,wcc_final_protocol as p
from experiments.bidir.run_wcc_final import receiver,fold,prepare_input
from experiments.bidir.ce_rng_replay import adapter
from collab.all45_nocam_vs_kd import classifier,take
from experiments.storage import RESULTS_ROOT,WEIGHTS_ROOT,require_external_output
W=require_external_output(RESULTS_ROOT/'bidir/wcc_p_beta30_outer_v1')
hist=RESULTS_ROOT/'bidir/wcc_csp_strength_v1/runs'
state=WEIGHTS_ROOT/'wcc_temporal_sensitivity_v1/student'
ds='BNCI2014001'
def folder(pair,d,s,z):return W/'runs'/pair/d/f's{s}_seed{z}'
def old(pair,d,s,z):return hist/pair/d/f's{s}_seed{z}'/'P'
def match(pair,d,s,z,y,ids,main,aux,folded):
    root=old(pair,d,s,z)
    file=root/'predictions.npz'
    assert f.sha(file)==p.read(root/'completion.json')['files']['predictions.npz']
    a=pair.split('_')[1]
    with np.load(file,allow_pickle=False) as data:
        for key,v in [('uids',ids),('y',y),(a,main),(a+'_aux',aux),(a+'_folded',folded)]:
            if not np.array_equal(data[key],v):raise ValueError((pair,d,s,z,key,'not exact',np.sum(data[key]!=v)))
    return f.sha(file)
@torch.no_grad()
def read(net,x,name,ad,head=None):
    raw=[];aux=[]
    hook=classifier(net,name).register_forward_hook(lambda m,i,z:raw.append(z.flatten(1).clone()))
    for chunk in x.split(32):
        if head is None:net(chunk)
        else:
            ad.forward(net,chunk)
            aux.append(take(head,len(chunk))[0])
    hook.remove()
    return (torch.cat(raw),torch.cat(aux)) if head is not None else torch.cat(raw)
def one(t,a,s,z,split,uids,ad,x):
    pair=t+'_'+a
    out=folder(pair,ds,s,z)
    if (out/'done.json').exists():return
    path=state/pair/f's{s}_seed{z}.pt'
    v=torch.load(path,map_location='cpu',weights_only=True)
    net=ad.build(2)
    net.load_state_dict(v['model'],strict=True)
    net.eval()
    h=receiver(net,a,'cam',2,42,input_samples=x.shape[-1],target_steps=4)
    h.load_state_dict(v['readout'],strict=True)
    h.eval()
    main,aux=read(net,x,a,ad,h)
    scores=[];errors=[]
    for b in (.5,.3):
        native=fold(net,h,a,'cam',alpha=b)
        actual=read(native,x,a,ad)
        fused=(1.-b)*main+b*aux
        err=float((actual-fused).abs().max())
        assert err<1e-4 and torch.equal(actual.argmax(1),fused.argmax(1)),(pair,s,z,b,err)
        scores.append(actual.argmax(1).numpy())
        errors.append(err)
    h.close()
    y=split['y_test']
    anchor=match(pair,ds,s,z,y,uids,main.argmax(1).numpy(),aux.argmax(1).numpy(),scores[0])
    out.mkdir(parents=True,exist_ok=True)

    np.savez(out/'scores.npz',main=main.numpy(),aux=aux.numpy(),y=y,uids=uids,b50=scores[0],b30=scores[1])
    f.write_json(out/'done.json',dict(dataset=ds,s=s,z=z,pair=pair,acc=[100*float((v==y).mean()) for v in scores],betas=[.5,.3],
        history=anchor,source=str(path),sha=f.sha(path),scores=f.sha(out/'scores.npz'),fold_error=errors))
if __name__=='__main__':
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    protocol=p.read(p.ROOT/'frozen.json')['protocol']
    for s in range(9):
        for z in [666,667,668]:
            data,split,tr,te=f.data_for(ds,s,z,protocol)
            assert len(te)==101 and len(tr)==43 and not set(tr)&set(te)
            for a in p.STUDENTS:
                ad=adapter(a,ds,22,torch.device('cpu'))
                x=prepare_input(a,ds,split,ad)[1]
                for t in p.TEACHERS:one(t,a,s,z,split,te,ad,x)
            print('PASS',s,z,flush=True)
    print('COMPLETE',flush=True)


from common import *
from inner import _run_teacher_trajectory
def train(t,ds,s,z,gpu):
    fr,split,prob,device,orders,k=init(t,ds,s,z,gpu)
    a=p.STUDENTS[0]
    cfg=get('wcc')[ds]
    pair=t+'_'+a
    rec=cfg[pair]
    for stu in p.STUDENTS:
        e=cfg[t+'_'+stu]
        check(e['teacher']==rec['teacher'] and all(e['params'][key]==rec['params'][key] for key in ['probe_lr','probe_wd','target_steps','probe_head_seed_offset','probe_clip']),'teacher sharing')
    check(rec['teacher']['epochs']==100,'teacher budget')
    folder=K/ds/f'{s}_{z}'/t
    folder.mkdir(exist_ok=True)
    r=ref(fr,pair,ds,s,z,t,rec['teacher'])
    start=time.monotonic()
    vals,trace,prep,lr=_run_teacher_trajectory(t,ds,split,k,z,device,r,fr['protocol'],rec['params'],orders)
    check(vals.shape==(100,len(prob),k,4) and torch.isfinite(vals).all(),'target integrity')
    np.save(folder/'tmp.npy',vals.cpu().numpy())
    (folder/'tmp.npy').replace(folder/'targets.npy')
    f.write_json(folder/'teacher.json',dict(model=t,ds=ds,s=s,z=z,sha=f.sha(folder/'targets.npy'),params=r['parameters'],probe=rec['params'],lr=lr,
       split=f.sha(folder.parent/'split.json'),orders=f.array_sha(torch.stack(orders).numpy()),recipe=f.sha(B/'wcc.yaml'),trace=trace,prep=prep,
       time=time.monotonic()-start,torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,runner=f.sha(B/'inner.py')))
    print('TARGET_OK',t,ds,s,z,tuple(vals.shape),flush=True)
if __name__=='__main__':
    _,t,d,s,z,_,gpu=sys.argv
    train(t,d,int(s),int(z),int(gpu))


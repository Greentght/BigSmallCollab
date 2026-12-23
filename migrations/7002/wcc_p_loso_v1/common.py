from inner import *
from prep import B
import yaml,shutil
def get(name):
    return yaml.safe_load((B/(name+'.yaml')).read_text())['entries']
def fetch(ds,s,z):
    path=K/ds/f'{s}_{z}'
    info=p.read(path/'split.json')
    raw=path.parent/'raw.npz'
    check(info['raw']==f.sha(raw.with_suffix('.json')) and p.read(raw.with_suffix('.json'))['sha']==f.sha(raw),'source hash')
    check(info['builder']==f.sha(B/'prep.py') and info['sha']==f.sha(path/'input.npz'),'CSP hash')
    with np.load(raw,allow_pickle=False) as a:
        x,y,u,h=(a[i] for i in ('x','y','uid','subject'))
    with np.load(path/'input.npz',allow_pickle=False) as a:
        tr,te,prob,folds=(a[i] for i in ('tr','te','prob','fold'))
    check((ds,s,z)==(info['ds'],info['s'],info['z']) and np.array_equal(tr,np.flatnonzero(h!=s)) and np.array_equal(te,np.flatnonzero(h==s)),'holdout')
    check(f.uid_hash(u[tr].tolist())==info['train'] and f.uid_hash(u[te].tolist())==info['test'],'ordered id')
    check(prob.shape==(len(tr),4) and np.isfinite(prob).all() and set(folds)=={0,1,2},'CSP')
    split=dict(x_cal_raw=x[tr],x_test_raw=x[te],y_cal=y[tr],y_test=y[te],train=u[tr].tolist(),val=u[te].tolist())
    return split,prob
def init(t,ds,s,z,gpu):
    from experiments.bidir.run_wcc_final import _setup_device
    device=_setup_device(gpu)
    check(shutil.disk_usage(W).free>4*1024**3,'disk guard')
    random.seed(z);np.random.seed(z)
    fr=p.read(p.ROOT/'frozen.json')
    split,prob=fetch(ds,s,z)
    n=len(prob)
    protocol=fr['protocol']
    g=torch.Generator().manual_seed(z+int(protocol['shuffle_seed_offset']))
    orders=[torch.randperm(n,generator=g) for _ in range(100)]
    classes=config.load_dataset_config(ds)['num_classes']
    print('READY',t,ds,s,z,n,len(split['val']),device,torch.__version__,np.__version__,flush=True)
    return fr,split,prob,device,orders,classes
def ref(fr,pair,ds,s,z,name,cfg):
    r=dict(fr['references'][p.ref_key(pair,ds,s,z)]['ce'][name])
    r['parameters']=dict(r['parameters'])
    for k in ['lr','weight_decay','optimizer_eps','optimizer_betas','clip_grad_norm','label_smoothing','batch_size','optimizer_type','randomness','epochs']:
        r['parameters'][k]=cfg[k]
    check(cfg['lr_schedule']['type']=='epoch_cosine' and cfg['lr_schedule']['update']=='epoch_end' and not cfg['weighted_ce'],'recipe')
    return r


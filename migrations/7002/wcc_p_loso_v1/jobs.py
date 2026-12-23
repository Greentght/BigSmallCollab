from plain import *
from teacher import train
def work(t,ds,s,z,gpu,stage):
    root=W/'runs'/ds/f'{s}_{z}'
    cache=K/ds/f'{s}_{z}'/t
    if stage=='full' and not (cache/'teacher.json').exists():
        train(t,ds,s,z,gpu)
        torch.cuda.empty_cache()
    fr,split,prob,device,orders,k=init(t,ds,s,z,gpu)
    def run(a,pair,cfg,out,target=None,params=None):
        return plain(fr,pair,ds,s,z,a,cfg,split,k,device,orders,out,target,params)
    if t==p.TEACHERS[0]:
        sc=get('student_ce')[ds]
        for a in p.STUDENTS:
            run(a,t+'_'+a,sc[a],root/'student_ce'/a)
    cfg=get('teacher_ft')[ds][t]
    target=run(t,t+'_'+p.STUDENTS[0],cfg,root/t/'teacher_ft')
    kd=get('kd_offline')[ds]
    for a in p.STUDENTS:
        pair=t+'_'+a
        e=kd[pair]
        for key in ['epochs','batch_size','lr','optimizer_type','weight_decay','optimizer_eps','optimizer_betas','label_smoothing','clip_grad_norm','randomness']:
            check(cfg[key]==e['teacher'][key],'KD teacher mismatch '+key)
        run(a,pair,e['student'],root/t/a/'kd_offline',target,e['params'])
    if stage=='full':
        from paired import both
        both(fr,split,prob,device,orders,k,t,ds,s,z,cache,root)
if __name__=='__main__':
    _,t,ds,s,z,stage,_,gpu=sys.argv
    with (W/'logs'/f'{t}_{ds}_{s}_{z}.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        work(t,ds,int(s),int(z),int(gpu),stage)


from paired import *
import csv
w,kd,tc,sc=[get(method) for method in ['wcc','kd_offline','teacher_ft','student_ce']]
fr=p.read(p.ROOT/'frozen.json')
print(fr['protocol']['model_seed_offsets'])
keys=['epochs','batch_size','lr','optimizer_type','weight_decay','optimizer_eps','optimizer_betas','label_smoothing','clip_grad_norm','randomness']
issues=[]
for d,n in p.DATASETS.items():
    for t in p.TEACHERS:
        for a in p.STUDENTS:
            pair=t+'_'+a
            r=w[d][pair]
            sp=p.job(pair,d,subject=0,seed=666)
            prev=p.expected_module(fr,sp)
            for key,v in r['params'].items():
                if key in prev and prev[key]!=v:issues.append((pair,d,key,v,prev[key]))
            if r['params']['head_model_seed_offset']!=fr['protocol']['model_seed_offsets'][a]:issues.append((pair,d,'offset'))
            for key in keys:
                for name,left,right in [('teacher',kd[d][pair]['teacher'],tc[d][t]),('kd',kd[d][pair]['student'],sc[d][a]),('wcc',r['student'],sc[d][a])]:
                    if left[key]!=right[key]:issues.append((d,pair,name,key,left[key],right[key]))
            check((r['params']['temperature'],r['params']['kd_weight'],r['fusion']['mode'])==(4.,.5,'raw_equal'),'lock')
            for s in range(n):
                for z in [666,667,668]:
                    for name in [t,a]:
                        tmp=ref(fr,pair,d,s,z,name,r['teacher' if name==t else 'student'])
                        check(tmp['parameters']['randomness']['implementation'] in ['model_isolated_streams_v1','legacy_pair_global_stream_v1'],'rng')
print('config issues',len(issues),issues[:4])
check(not issues,'config differences')
for seed in (666,667,668):
    split,q=fetch('BNCI2014001',0,seed)
    print(seed,q.shape,len(split['val']))
print('PASS 45 task-pairs, 1269 splits + three pilot CSP tables')


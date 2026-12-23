from dispatch import *
import numpy as np
lock=(W/'controller.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
jobs=groups(666)
check(len(jobs)==141,'47x3')
matches=[]
for t,ds,s,z in jobs:
    if t!=p.TEACHERS[0]:continue
    prev=W.parent/'wcc_mi_matched_inner_v1'/'runs'/ds/f's{s}_seed{z}'/'cbramod'/'ifnet'/'0'/'scores.npz'
    if prev.exists():
        with np.load(prev,allow_pickle=False) as a:
            ids=a['uids'].astype(str).tolist()
        new=p.read(K/ds/f'{s}_{z}'/'split.json')['val']
        matches.append([ds,s,len(ids),len(new),set(ids)==set(new)])
writejson(W/'reuse.json',dict(previous_inner_validation_matches=matches))
print('PREVIOUS VAL SETS',len(matches),sum(i[-1] for i in matches))
stage('pilot',jobs[:3],base)
stage('readout',jobs,base)
stage('grid',jobs,[[t,l] for t in [1,2,4] for l in [25,50,75] if [t,l]!=base[0]])
subprocess.run([*py,str(B/'report.py'),'select'],check=True)
choice=p.read(W/'choice.json')['candidate']
if choice:
    cs=base if choice[:2]==base[0] else base+[choice[:2]]
    for z in (667,668):
        subprocess.run(['nice','-n','10',*py,str(B/'prep.py'),str(z)],check=True)
        stage(f'confirm{z}',groups(z),cs)
    subprocess.run([*py,str(B/'report.py'),'confirm'],check=True)
writejson(W/'completion.json',dict(status='PASS',candidate=choice,decision=p.read(W/'decision.json')))
print('COMPLETE',flush=True)


from dispatch import *
import runpy
require_report_output=runpy.run_path('/home/lixinli/BigSmallCollab/experiments/storage.py')['require_report_output']
import numpy as np,csv
def main():
    rows=[]
    for ds,n in p.DATASETS.items():
        for t in p.TEACHERS:
            for a in p.STUDENTS:
                vals=[]
                for z in (666,667,668):
                    fold=[]
                    for s in range(n):
                        root=W/'runs'/ds/f'{s}_{z}'
                        ids=p.read(K/ds/f'{s}_{z}'/'split.json')
                        cell=[]
                        for dest in [root/t/'teacher_ft',root/'student_ce'/a,root/t/a/'kd_offline',root/t/a/'wcc',root/t/a/'csp_tkd']:
                            d=p.read(dest/'done.json')
                            check(sha(dest/'scores.npz')==d['scores'],'scores')
                            with np.load(dest/'scores.npz',allow_pickle=False) as v:
                                if 'uid_test' in v:
                                    uid,y,pred=v['uid_test'],v['y'],v['test'].argmax(1)
                                    acc=d['acc']
                                else:
                                    uid,y=v['val'],v['y_val']
                                    pred=(.5*v['main_val']+.5*v['aux_val']).argmax(1)
                                    acc,=d['acc']
                                    check(d['error']<1e-4,'folding')
                            check(p.f.uid_hash(uid.tolist())==ids['test'] and len(y)==ids['n_test'],'holdout')
                            if cell:check(np.array_equal(y,y0),'label order')
                            else:y0=y.copy()
                            check(abs(100*(pred==y).mean()-acc)<1e-7,'metric')
                            cell.append(acc)
                        fold.append(cell)
                    vals.append(np.mean(fold,0))
                avg=np.mean(vals,0)
                rows.append([ds,t,a,*avg,avg[4]-avg[1],avg[4]-avg[2],avg[4]-avg[3]])
    check(len(rows)==45,'pair count')
    out=require_report_output('wcc_p_loso_v1/accuracy.csv')
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as handle:
        cw=csv.writer(handle)
        cw.writerow(['task','teacher','student','teacher_10','student_100','classic_kd','wcc','csp_tkd','delta_ce_pp','delta_kd_pp','delta_wcc_pp'])
        for r in rows:cw.writerow(r[:3]+[f'{x:.2f}' for x in r[3:]])
    print('VERIFIED',out,flush=True)
if __name__=='__main__':main()


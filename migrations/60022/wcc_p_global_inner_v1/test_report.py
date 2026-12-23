import report as r
import numpy as np,tempfile
from pathlib import Path
def fake(z,t,l):
    scores=np.full(23,61.)
    scores[22]=1.
    scores[6]=90.
    scores[7]=95.
    if t==2 and l==50:scores[2]=64.
    return {d:np.broadcast_to(scores,(n,3,3,23)) for d,n in r.p.DATASETS.items()}
r.load=fake
with tempfile.TemporaryDirectory(dir=r.K) as temp:
    r.W=r.out=Path(temp)
    r.require_report_output=lambda p:p
    r.select()
    assert r.p.read(r.W/'choice.json')['candidate']==[2,50,0,50]
    r.confirm()
    d=r.p.read(r.W/'decision.json')
    assert d['selected']==[2,50,0,50] and d['paired_CI95']==[3.,3.]
    assert len((r.W/'confirm.csv').read_text().splitlines())==46
    print('PASS synthetic selection + lock, paired confirmation, P0-P3, 45 cells and report')
    old=fake
    r.load=lambda z,t,l:old(z,4,50)
    r.confirm()
    assert r.p.read(r.W/'decision.json')['selected']==list(r.P0)
    print('PASS synthetic no gain -> P0')


from pathlib import Path
import os,csv,json,io,copy,re,yaml
from experiments.registry import digest
X=Path(os.environ['X'])
B=X/'before'
changes={}
def edit(f,a,b):
    f=Path(f)
    txt=changes.get(f,(B/f).read_text())
    assert txt.count(a)==1,(a,f)
    changes[f]=txt.replace(a,b)
f='experiments/registry.py'
edit(f,'aux_ce_weight head_lr_mult head_seed_offset','aux_ce_weight aux_head_lr head_seed_offset')
edit(f,'probe_head_seed_offset low_shot_lr_ref_trials probe_optimizer','probe_head_seed_offset probe_optimizer')
edit(f,'            "low_shot_lr_ref_trials",\n','')
edit(f,'            "probe_lr",\n','            "probe_lr",\n            "aux_head_lr",\n')
f='experiments/wcc.py'
scale=' * max(1.0, p["low_shot_lr_ref_trials"] / len(t.y))'
edit(f,'lr = p["probe_lr"]'+scale,'lr = p["probe_lr"]')
edit(f,'n.attach(\n        params, n.cfg["lr"] * p["head_lr_mult"]'+scale+'\n    )','n.attach(params, p["aux_head_lr"])')
edit('experiments/wcc_p.py','lr = n.cfg["lr"] * p["head_lr_mult"]'+scale+'\n    n.attach(head.parameters(), lr)','n.attach(head.parameters(), p["aux_head_lr"])')
f='tests/test_wcc_p.py'
edit(f,'probe_lr=.01, low_shot_lr_ref_trials=40,','probe_lr=.01,')
edit(f,'head_lr_mult=.4,','aux_head_lr=.004,')
edit(f,'        self.assertIn("csp_oof", t.trace)','''        self.assertEqual(t.trace["models"]["teacher"]["probe_lr"], .01)
        self.assertEqual(t.trace["models"]["student"]["head_lr"], .004)
        self.assertIn("csp_oof", t.trace)''')
edit(f,'    def test_missing_and_locked(self):','''    def test_explicit_initial_rates(self):
        r = registry.Registry()
        for method in ("wcc", "wcc_p", "wcc_linear_post"):
            for ds, entries in r.docs[method]["entries"].items():
                for key, entry in entries.items():
                    p = entry["params"]
                    self.assertNotIn("head_lr_mult", p)
                    self.assertNotIn("low_shot_lr_ref_trials", p)
                    self.assertGreater(p["aux_head_lr"], 0)
                    if ds == "AlexMI":
                        self.assertEqual(p["probe_lr"], .001)
                        expected = .0013333333333333335 if key.endswith("_ifnet") else .05
                        self.assertEqual(p["aux_head_lr"], expected)
                    elif ds == "BNCI2014004":
                        self.assertEqual(p["probe_lr"], .0003)
                        self.assertEqual(p["aux_head_lr"], .0004 if key.endswith("_ifnet") else .02)

    def test_missing_and_locked(self):''')
f="EXPERIMENTS.md"
edit(f,'学生辅助头按 '+chr(96)+'head_lr_mult'+chr(96)+' 缩放初始值','学生辅助头使用配对内的 '+chr(96)+'aux_head_lr'+chr(96))
a=next(l for l in changes[Path(f)].splitlines() if '小样本时 WCC' in l)
edit(f,a,a.split('小样本时 WCC')[0]+'WCC、WCC-P 和 Linear 的探针与辅助头分别使用 probe_lr 和 aux_head_lr，初值与样本数、主干学习率无关。')
f='docs/wcc_p.md'
a=re.search('教师探针和学生辅助头的初始学习率按.*?。',(B/f).read_text()).group()
edit(f,a,'教师探针和学生辅助头分别从配对的 probe_lr 和 aux_head_lr 读取固定初值。校准集大小变化不改变初值。')
old=json.loads((X/'old_plans.json').read_text())
updates={}
for m in ('wcc','wcc_p','wcc_linear_post'):
    f=Path('configs/final/'+m+'.yaml')
    txt=(B/f).read_text()
    doc=yaml.safe_load(txt)
    lines=txt.splitlines(True)
    for i,line in enumerate(lines):
        if re.fullmatch(r'  [\w-]+:\n',line):d=line.strip()[:-1]
        if re.fullmatch(r'    \w+:\n',line):k=line.strip()[:-1]
        if '        head_lr_mult:' in line:
            item=doc['entries'][d][k]
            p=item['params']
            assert p.pop('low_shot_lr_ref_trials')==40
            lr=item['student']['lr']*p.pop('head_lr_mult')
            assert p['probe_lr']==.0003
            if d=='AlexMI':
                lr=.0013333333333333335 if k.endswith('_ifnet') else .05
                p['probe_lr']=.001
            p['aux_head_lr']=lr
            lines[i]=f'        aux_head_lr: {lr}\n'
            q=next(copy.deepcopy(x) for x in old if (x['method'],x['dataset'],x['key'])==(m,d,k))
            orig=q.pop('config_sha256')
            q.pop('source')
            q.pop('source_config_sha256')
            assert digest(q)==orig
            q['params']=dict(p,head_lr_schedule=q['params']['head_lr_schedule'])
            updates[m,d,k]=(orig,digest(q))
        if '        low_shot_lr_ref_trials:' in line:lines[i]=''
        if '        probe_lr:' in line:lines[i]=f'        probe_lr: {p["probe_lr"]}\n'
    changes[f]=''.join(lines)
    assert yaml.safe_load(changes[f])==doc
assert len(updates)==135
for f in map(Path,['configs/verified.csv','configs/wcc_p_recipes.csv']):
    lines=(B/f).read_bytes().decode().splitlines(True)
    for i,row in enumerate(csv.DictReader(lines),1):
        m,d,k=row['method'],row['dataset'],row['key']
        if (m,d,k) not in updates:continue
        before,after=updates.pop((m,d,k))
        assert before==row['config_sha256']
        lines[i]=lines[i].replace(before,after,1)
        if d in ('AlexMI','BNCI2014004'):
            lines[i]=lines[i].replace(row['source']+',','docs/wcc_p.md#explicit-lr,',1)
            lines[i]=lines[i].replace(','+row['source_config_sha256'],','+before,1)
    changes[f]=''.join(lines)
assert not updates
for f in changes:assert f.read_bytes()==(B/f).read_bytes(),f
for f,txt in changes.items():f.write_bytes(txt.encode())
print('Updated',len(changes),'files, 135 plans')


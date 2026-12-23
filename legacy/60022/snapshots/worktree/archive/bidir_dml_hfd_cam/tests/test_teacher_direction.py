import copy
import json

import pytest

from experiments.bidir import teacher_direction_protocol as protocol


def test_exact_scope_budget_and_direction_design():
    cfg=protocol.settings()
    assert sum(c['subjects']*3 for c in cfg['cases'])==141
    assert 2*4*141+141==1269
    for case in cfg['cases']:
        base=case['base'];a,b=base['weight'],base['weight_big'];total=a+b
        candidates=case['direction_candidates']
        assert candidates['D2']['weight']+candidates['D2']['weight_big']==pytest.approx(total)
        assert candidates['D3']['weight']+candidates['D3']['weight_big']==pytest.approx(total)
        assert candidates['D2']['weight']/candidates['D2']['weight_big']==pytest.approx(4)
        assert candidates['D3']['weight']/candidates['D3']['weight_big']==pytest.approx(.25)
        if a==b:assert candidates['D1']==dict(weight=a*2,weight_big=b*2)
        else:assert candidates['D1']==dict(weight=total/2,weight_big=total/2)
        assert candidates['D4']==dict(weight=a/2,weight_big=b/2)


def test_teacher_overrides_include_zero_wd_without_mutating_fixed_student():
    cfg=protocol.settings();original=copy.deepcopy(cfg)
    case=next(c for c in cfg['cases'] if c['pair']=='mirepnet_adfcnn')
    spec=protocol.job(cfg,{},case,0,666,'C','C3')
    actual=protocol.runtime_config(cfg,spec)
    assert actual['teacher_training']['mirepnet']['weight_decay']==0
    assert actual['teacher_training']['mirepnet']['lr']==case['base']['teacher_lr']
    assert actual['student_training']==cfg['student_training']
    assert cfg==original


def retain(root,spec,score):
    out=protocol.folder(root,spec);out.mkdir(parents=True,exist_ok=True)
    (out/'predictions.npz').write_bytes(b'predictions retained without model checkpoints')
    identity=dict(big_training=dict(lr=spec['teacher_lr'],weight_decay=spec['teacher_weight_decay']),
        small_training=dict(lr=spec['student_lr'],weight_decay=spec['student_weight_decay']),
        batch_size=spec['batch_size'],directional_loss_parameters=dict(big_DS=spec['alpha_big'],small_DS=spec['alpha'],
            small_from_big_KL=spec['weight'],big_from_small_KL=spec['weight_big'],temperature=spec['temperature']))
    doc=dict(job=spec,identity=identity,method='dml_ds',epochs=100,evaluation_scope='validation',
             models={'ifnet':{'balanced_accuracy':score}},outer_test_result=100-score)
    protocol.write_json(out/'evaluation.json',doc)
    protocol.write_json(out/'completion.json',dict(job_id=spec['id'],evaluation_sha256=protocol.sha(out/'evaluation.json'),
        predictions_sha256=protocol.sha(out/'predictions.npz')))


def fake_c_jobs(cfg,root):
    case=cfg['cases'][0];jobs=[]
    for index in range(5):
        for seed in cfg['seeds']:
            spec=protocol.job(cfg,dict(baseline_results={f"{case['pair']}:{case['dataset']}:0:{seed}":{'search':{}}}),
                              case,0,seed,'C',f'C{index}')
            spec.pop('reuse',None);spec['id']=protocol.digest({k:v for k,v in spec.items() if k!='id'})
            jobs.append(spec);retain(root,spec,60. if index==1 else 50.)
    return jobs


def test_c_selection_locks_teacher_before_d_and_d0_reuses_exact_validation(tmp_path,monkeypatch):
    cfg=protocol.settings();cfg['cases']=[copy.deepcopy(cfg['cases'][0])];cfg['cases'][0]['subjects']=1
    monkeypatch.setattr(protocol,'roots',lambda c:(tmp_path,tmp_path))
    jobs=fake_c_jobs(cfg,tmp_path);selected=protocol.select(cfg,tmp_path,jobs,'C')
    assert list(selected['teacher_selected'].values())==['C1'] and not selected['test_data_used']
    spec=protocol.job(cfg,{},cfg['cases'][0],0,666,'D','D0',selected,jobs)
    assert 'reuse' in spec and protocol.complete(tmp_path,spec)
    assert spec['teacher_lr']==cfg['cases'][0]['teacher_candidates']['C1']['teacher_lr']
    assert not protocol.folder(tmp_path,spec).exists()
    with pytest.raises(ValueError,match='complete unique'):
        protocol.select(cfg,tmp_path,jobs[:-1],'C')


def test_outer_tests_cannot_select_and_reuse_cannot_hide_parameter_changes(tmp_path,monkeypatch):
    cfg=protocol.settings();cfg['cases']=[copy.deepcopy(cfg['cases'][0])];cfg['cases'][0]['subjects']=1
    monkeypatch.setattr(protocol,'roots',lambda c:(tmp_path,tmp_path))
    jobs=fake_c_jobs(cfg,tmp_path);chosen=protocol.select(cfg,tmp_path,jobs,'C')
    spec=protocol.job(cfg,{},cfg['cases'][0],0,666,'D','D0',chosen,jobs)
    altered=copy.deepcopy(spec);altered['teacher_lr']*=2
    with pytest.raises(ValueError,match='Actual optimizer'):
        protocol.complete(tmp_path,altered)
    path=protocol.result_path(tmp_path,jobs[0]);doc=json.loads(path.read_text());doc['evaluation_scope']='test';protocol.write_json(path,doc)
    protocol.write_json(path.with_name('completion.json'),dict(job_id=jobs[0]['id'],evaluation_sha256=protocol.sha(path),
        predictions_sha256=protocol.sha(path.with_name('predictions.npz'))))
    with pytest.raises(ValueError,match='scope'):
        protocol.select(cfg,tmp_path,jobs,'C')

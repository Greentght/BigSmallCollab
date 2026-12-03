import copy

import pytest

from experiments.bidir import final_dml_config as final
from experiments.bidir.final_dml_reproduce import numerical_config,frozen_for,single_interop_request


def test_one_parameter_file_has_both_methods_for_all_45_pairs_without_search_history_or_scores():
    document=final.load();count=0
    for dataset,pairs in document.items():
        for label,methods in pairs.items():
            for method,p in methods.items():
                assert not {'parameter_profile','parameter_origin','parameter_status'}.intersection(p)
                assert p['method']==method and p['dataset']==dataset and p['model_name']==label
                count+=1
    assert count==90


def test_actual_runtime_values_are_resolved_from_final_yaml_in_both_receiving_directions():
    for pairs in final.load().values():
        for methods in pairs.values():
            for p in methods.values():
                pair=p['teacher_model_name'].lower()+'_'+p['student_model_name'].lower()
                cfg,s=final.runtime(p,pair,0,666);big,small=pair.split('_')
                assert cfg['teacher_training'][big]['lr']==p['teacher']['lr']
                assert cfg['student_training'][small]['weight_decay']==p['student']['weight_decay']
                assert s['batch_size']==p['batch_size']
                assert s['alpha_big']==p['alpha_teacher'] and s['alpha']==p['alpha_student']
                assert s['weight_big']==p['lambda_teacher_from_student'] and s['weight']==p['lambda_student_from_teacher']
                assert s['temperature']==p['temperature']
                numerical_config(dict(parameters=p,runtime_config=cfg,spec=s))
                assert cfg['mirepnet_input']=='8_30_calibration_EA'


def test_a_learning_rate_change_in_yaml_changes_the_runtime_not_a_historical_default():
    p=copy.deepcopy(final.load()['BNCI2014001']['CBraMod-IFNet']['dml_ds'])
    p['student']['lr']=.000123;p['student']['weight_decay']=.004321
    cfg,spec=final.runtime(p,'cbramod_ifnet',0,666)
    assert cfg['student_training']['ifnet']['lr']==.000123
    assert cfg['student_training']['ifnet']['weight_decay']==.004321
    assert spec['student_lr']==.000123 and spec['student_weight_decay']==.004321


@pytest.mark.parametrize('field',['accuracy_percent','scores','test_result'])
def test_final_yaml_rejects_cached_scores(field):
    d=final.load();d['BNCI2014001']['CBraMod-IFNet']['dml_ds'][field]=99
    with pytest.raises(ValueError,match='Scores are forbidden'):final.validate(d)


def test_each_method_can_own_its_fixed_optimizer_recipe():
    d=final.load();d['BNCI2014001']['CBraMod-IFNet']['dml_ds_at']['student']['lr']*=2
    final.validate(d)


def test_search_publication_cannot_replace_fixed_parameters(tmp_path,monkeypatch):
    original=final.load();changed=copy.deepcopy(original)
    changed['BNCI2014001']['CBraMod-IFNet']['dml_ds']['student']['lr']*=2
    path=tmp_path/'fixed.yaml';path.write_text('original bytes')
    monkeypatch.setattr(final,'CONFIG',path)
    monkeypatch.setattr(final,'load',lambda:original)
    monkeypatch.setattr(final,'build',lambda:(changed,{}))
    monkeypatch.setattr(final,'write_json',lambda *a,**kw:None)
    with pytest.raises(ValueError,match='cannot be automatically replaced'):
        final.publish()
    assert path.read_text()=='original bytes'


def test_identity_fields_required_by_legacy_at_are_preserved_in_the_runtime_bridge():
    job=dict(spec=dict(pair='cbramod_ifnet',dataset='BNCI2014001',subject=0,seed=666,runtime_sha256='runtime'),
             context=dict(source_identity=dict(source_manifest_sha256='data',train_uid_sha256='cal',test_uid_sha256='test')))
    f=frozen_for(job,{'cbramod':{'sha256':'weights'}})
    assert f['runtime_sha256']=='runtime'
    assert f['references']['cbramod_ifnet:BNCI2014001:0:666']['train_uid_sha256']=='cal'


def test_legacy_interop_request_is_idempotent_and_restores_the_original_api():
    class API:
        def __init__(self):self.count=1;self.calls=0
        def get_num_interop_threads(self):return self.count
        def set_num_interop_threads(self,n):self.calls+=1;raise RuntimeError('pool already configured')
    api=API();original=api.set_num_interop_threads
    with single_interop_request(api):
        api.set_num_interop_threads(1)
        assert api.calls==0
        with pytest.raises(ValueError,match='one inter-op'):api.set_num_interop_threads(2)
    assert api.set_num_interop_threads==original


def test_completed_canonical_results_can_recover_a_lost_manifest_reference(tmp_path,monkeypatch):
    import json
    monkeypatch.setattr(final,'OUTPUT',tmp_path)
    monkeypatch.setattr(final,'completion',lambda _:True)
    for name in ('b','a'):
        out=tmp_path/'dml_ds_at'/name;out.mkdir(parents=True)
        (out/'canonical_completion.json').write_text('{}')
        job=dict(pair='cbramod_ifnet',dataset='BNCI2014001',subject=0,seed=666,
            spec=dict(method='dml_ds_at'),parameters=dict(setting=1),context=dict(baseline=dict(evaluation_sha256='base')))
        (out/'job.json').write_text(json.dumps(job))
    refs=final.canonical_references()
    key=('cbramod_ifnet','BNCI2014001',0,666,'dml_ds_at',final.digest(dict(setting=1)),'base')
    assert refs[key]==str(tmp_path/'dml_ds_at/a/evaluation.json')
    assert len(refs)==1

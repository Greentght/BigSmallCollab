import json
import pytest
import yaml
from experiments.bidir import fixed_ce_reference as fixed
from experiments.bidir.nine_tuning_protocol import digest


def test_reference_is_independent_of_the_compared_teacher(monkeypatch):
    entry=dict(path='retained/evaluation.json',evaluation_sha256='same',predictions_sha256='same')
    monkeypatch.setattr(fixed,'registry',lambda:{('BNCI2014004','eegnet',0,666):entry})
    monkeypatch.setattr(fixed,'sha',lambda _: 'same')
    a=dict(dataset='BNCI2014004',subject=0,seed=666,pair='mirepnet_eegnet')
    b=dict(a,pair='cbramod_eegnet')
    assert fixed.reference(a,'eegnet')==fixed.reference(b,'eegnet')==entry


def test_parameter_edits_do_not_relabel_retained_ce(tmp_path,monkeypatch):
    params={'BNCI2014004':{'EEGNet':dict(method='ce',batch_size=8,lr=.001)}}
    config=tmp_path/'params.yaml';config.write_text(yaml.safe_dump(params))
    registry=tmp_path/'sources.json';registry.write_text(json.dumps(dict(parameter_sha256=digest(params),records=[])))
    monkeypatch.setattr(fixed,'CONFIG',config);monkeypatch.setattr(fixed,'REGISTRY',registry)
    fixed.registry.cache_clear()
    assert fixed.registry()=={}
    params['BNCI2014004']['EEGNet']['batch_size']=32
    config.write_text(yaml.safe_dump(params));fixed.registry.cache_clear()
    with pytest.raises(ValueError,match='cannot be relabeled'):fixed.registry()
    fixed.registry.cache_clear()


def test_registry_can_be_rebuilt_only_from_matching_retained_ce(tmp_path,monkeypatch):
    params={'BNCI2014004':{'EEGNet':dict(method='ce',batch_size=8,lr=.001)}}
    config=tmp_path/'params.yaml';original=yaml.safe_dump(params);config.write_text(original)
    registry=tmp_path/'sources.json'
    monkeypatch.setattr(fixed,'CONFIG',config);monkeypatch.setattr(fixed,'REGISTRY',registry)
    monkeypatch.setattr(fixed,'require_report_output',lambda p:p)
    monkeypatch.setattr(fixed,'build',lambda _: (params,[]))
    fixed.registry.cache_clear()
    assert fixed.prepare([])=={}
    assert config.read_text()==original
    registry.unlink();fixed.registry.cache_clear()
    monkeypatch.setattr(fixed,'build',lambda _: ({'different_parameters':True},[]))
    with pytest.raises(ValueError,match='does not match'):fixed.prepare([])
    assert config.read_text()==original and not registry.exists()
    fixed.registry.cache_clear()

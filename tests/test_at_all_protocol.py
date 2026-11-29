import json

import pytest

from experiments.bidir.at_all_protocol import complete, settings, sha


def test_scope_is_one_fixed_at_condition_and_reuses_the_known_cells():
    cfg=settings()
    assert len(cfg['teachers'])==len(cfg['students'])==3
    assert sum(cfg['datasets'].values())*len(cfg['seeds'])*9==1269
    assert sum(cfg['datasets'][d] for d in cfg['reuse_completed_cbramod_eegnet'])*3==54
    assert cfg['epochs']==100 and cfg['at_weight']==1 and cfg['mirepnet_input']=='8_30_calibration_EA'


def test_completed_reader_rejects_twenty_epochs_without_needing_model_weights(tmp_path):
    result=tmp_path/'evaluation.json';pred=tmp_path/'predictions.npz'
    pred.write_bytes(b'retained predictions')
    result.write_text(json.dumps({'identity':{'epochs':20,'smoke':False}}))
    marker={'job_id':'test','evaluation_sha256':sha(result),'predictions_sha256':sha(pred)}
    (tmp_path/'at_completion.json').write_text(json.dumps(marker));job={'id':'test','output':str(tmp_path)}
    with pytest.raises(ValueError,match='100-epoch'):complete(job)
    result.write_text(json.dumps({'identity':{'epochs':100,'smoke':False}}));marker['evaluation_sha256']=sha(result)
    (tmp_path/'at_completion.json').write_text(json.dumps(marker))
    assert complete(job)

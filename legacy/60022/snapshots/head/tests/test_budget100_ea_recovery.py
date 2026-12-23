"""An EA audit must retain strict trial and initialization checks."""
import copy

import numpy as np
import pytest

from experiments.bidir.recover_budget100_ea import validate_identity, verify_predictions


def identity(ea):
    return {'dataset':'BNCI2014001-4','pair':'mirepnet_eegnet','subject':8,'seed':667,
            'source_manifest_sha256':'source','train_uid_sha256':'calibration',
            'test_uid_sha256':'test','initial_model_sha256':['big','small'],
            'mirepnet_ea_sha256':ea}


def test_ea_review_requires_exact_canonical_transform():
    old,new=identity('historical'),identity('canonical')
    validate_identity(old,new,'historical','canonical')
    with pytest.raises(ValueError,match='canonical'):
        validate_identity(old,identity('different'),'historical','canonical')
    with pytest.raises(ValueError,match='historical'):
        validate_identity(identity('unexpected'),new,'historical','canonical')


@pytest.mark.parametrize('field,value',[
    ('train_uid_sha256','other_train'),('test_uid_sha256','other_test'),
    ('source_manifest_sha256','other_source'),('initial_model_sha256',['changed','small']),
])
def test_ea_review_rejects_changed_trials_source_or_initialization(field,value):
    old,new=identity('historical'),identity('canonical')
    new[field]=copy.deepcopy(value)
    with pytest.raises(ValueError,match=field):
        validate_identity(old,new,'historical','canonical')


def test_review_checks_physical_prediction_trials(tmp_path):
    old,new=tmp_path/'old',tmp_path/'new'
    old.mkdir();new.mkdir()
    values={'uids':np.array(['trial1','trial2']),'y':np.array([0,1]),'big':np.array([0,1]),'small':np.array([1,1])}
    np.savez_compressed(old/'predictions.npz',**values)
    np.savez_compressed(new/'predictions.npz',**values)
    verify_predictions(new/'evaluation.json',old/'evaluation.json')
    values['uids']=np.array(['trial2','trial1'])
    np.savez_compressed(new/'predictions.npz',**values)
    with pytest.raises(ValueError,match='trials or labels'):
        verify_predictions(new/'evaluation.json',old/'evaluation.json')

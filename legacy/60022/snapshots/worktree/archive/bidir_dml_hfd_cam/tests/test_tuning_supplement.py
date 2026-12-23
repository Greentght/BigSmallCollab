"""Resource reservations and the 100-epoch supplement retain experimental settings."""
from pathlib import Path
import yaml

from experiments.bidir.tuning_resources import choose_gpu


def test_reserved_workers_count_before_cuda_registration():
    devices={0:{10,11},1:{12},2:{13,14,15}}
    active={20:{'gpu':0,'folder':'a'},12:{'gpu':1,'folder':'b'}}
    assert choose_gpu(devices,active)==1
    assert choose_gpu({0:{10,11}}, {20:{'gpu':0,'folder':'a'}}) is None


def test_supplement_changes_budget_without_changing_search():
    base=Path(__file__).resolve().parents[1]/'configs/experiments'
    a=yaml.safe_load((base/'fewshot_dml_ds_tuning_v1.yaml').read_text())
    b=yaml.safe_load((base/'fewshot_dml_ds_tuning_100ep_v1.yaml').read_text())
    assert b['teachers']==['mirepnet','cbramod'] and a['output_root']!=b['output_root']
    for field in ('datasets','students','seeds','stage_a','stage_b','micro_batch','alpha',
                  'calibration_fraction','test_fraction','inner_validation_fraction','inner_seed_offset'):
        assert a[field]==b[field]
    for teacher in b['teachers']:
        assert b['teacher_training'][teacher]['epochs']==100
        assert {k:v for k,v in a['teacher_training'][teacher].items() if k!='epochs'} == \
               {k:v for k,v in b['teacher_training'][teacher].items() if k!='epochs'}

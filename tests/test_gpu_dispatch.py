from experiments.bidir.gpu_dispatch import settings,eligible_gpus


def card(gpu,util,count,free=16000):
    return dict(gpu=gpu,utilization_percent=util,free_mb=free,pids=list(range(gpu*100,gpu*100+count)))


def test_low_utilization_can_accept_three_or_more_existing_processes():
    choices=eligible_gpus([card(0,70,5),card(1,100,1)],{},settings())
    assert [x['gpu'] for x in choices]==[0,1]
    assert choices[0]['reason']=='utilization_below_100'


def test_saturated_gpu_uses_strict_three_process_gate():
    choices=eligible_gpus([card(0,100,2),card(1,100,3),card(2,100,4)],{},settings())
    assert [x['gpu'] for x in choices]==[0]
    assert choices[0]['reason']=='saturated_process_count_below_3'


def test_lowest_utilization_wins_before_process_count():
    assert eligible_gpus([card(0,95,1),card(1,40,5)],{},settings())[0]['gpu']==1


def test_memory_guard_and_unavailable_utilization_remain_enforced():
    assert eligible_gpus([card(0,0,0,8000),card(1,None,0)],{},settings())==[]


def test_pending_cuda_worker_reserves_gpu_without_double_counting_registered_worker():
    records=[card(0,20,3),card(1,50,3)]
    assert eligible_gpus(records,{999:{'gpu':0}},settings())[0]['gpu']==1
    assert eligible_gpus(records,{0:{'gpu':0}},settings())[0]['gpu']==0


def test_preferred_gpu_is_preserved_for_resume_checks():
    records=[card(0,20,1),card(1,80,2)]
    assert eligible_gpus(records,{},settings(),preferred_gpu=1)[0]['gpu']==1


def test_resource_wrapper_files_do_not_modify_frozen_numerical_fingerprints():
    from experiments.bidir import tuned_at_protocol,teacher_direction_protocol
    for protocol in (tuned_at_protocol,teacher_direction_protocol):
        _,files=protocol.fingerprint()
        assert not {'experiments/bidir/gpu_dispatch.py','experiments/bidir/launch_gpu_dispatch.py',
                    'configs/experiments/gpu_dispatch.yaml'}.intersection(files)

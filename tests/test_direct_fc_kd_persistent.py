"""Resource-only process reuse must never allow a fifth host worker."""
from copy import deepcopy
import pytest
from experiments.bidir import direct_fc_kd_persistent_resource as pool
from experiments.bidir import direct_fc_kd_protocol as p


def event(continuing):
    frozen=dict(code_sha256={'experiments/bidir/queue_direct_fc_kd.py':'original'})
    e=dict(continuation=continuing,pid=111,shared_workers_before=4 if continuing else 3,
        host_workers_limit=4,controller_nice=0,worker_nice=10,CPU_threads=1,interop_threads=1,
        dataloader_workers=0,poll_seconds=10,
        selected_gpu=dict(free_mb=16000,utilization_percent=100,processes=1,pids=[111] if continuing else [],pending_cuda=0),
        thread_environment={k:'1' for k in p.THREAD_KEYS},frozen_sha256=p.f.digest(frozen),
        dispatcher_sha256=p.f.sha(pool.__file__) if continuing else 'original')
    return frozen,e


def test_fresh_and_continuing_workers_use_different_capacity_accounting():
    for continuing in (False,True):
        frozen,e=event(continuing)
        assert pool.audit_event(e,dict(host_workers_limit=4),frozen)==4
        e['shared_workers_before']+=1
        with pytest.raises(ValueError,match='resource policy'):
            pool.audit_event(e,dict(host_workers_limit=4),frozen)


@pytest.mark.parametrize('change',[dict(pid=222),dict(poll_seconds=9),dict(worker_nice=19),
                                  dict(CPU_threads=2),dict(dispatcher_sha256='changed')])
def test_existing_pid_poll_priority_threads_and_policy_proved(change):
    frozen,e=event(True)
    e.update(change)
    with pytest.raises(ValueError,match='resource policy'):
        pool.audit_event(e,dict(host_workers_limit=4),frozen)


def test_gpu_memory_and_saturated_process_guards_apply_to_reuse():
    frozen,e=event(True)
    for values in (dict(free_mb=8191),dict(processes=3),dict(pending_cuda=1)):
        changed=deepcopy(e)
        changed['selected_gpu'].update(values)
        with pytest.raises(ValueError,match='resource policy'):
            pool.audit_event(changed,dict(host_workers_limit=4),frozen)


def test_resource_policy_preserves_numerical_identity():
    result=pool.policy(dict(protocol='unchanged'))
    assert result['numerical_identity_changed'] is False
    assert result['host_workers_limit']==4
    assert result['poll_seconds']>=10

"""Boundary and reservation checks for the explicit tune_001 shared-GPU rule."""
from experiments.finetune import dispatch_universal_brain_001 as dispatch


def gpu(index, utilization=100, free=6000, processes=2):
    return dict(gpu=index, utilization_pct=utilization, free_mib=free,
                total_processes=processes)


def test_exact_admission_boundaries_and_ranking():
    devices=[gpu(0,0,50000,0),gpu(1),gpu(2,100,6000,3),gpu(3,99,6000,9),
             gpu(4,0,5999,0),gpu(5,20,8000,1),gpu(6,20,9000,1),gpu(10,0,9000,0)]
    assert [g['gpu'] for g in dispatch.eligible_devices(devices,set())]==[6,5,1,3]


def test_one_own_worker_per_gpu_with_four_eligible_devices():
    devices=[gpu(i,50,16000,1) for i in range(1,5)]
    assert [g['gpu'] for g in dispatch.eligible_devices(devices,{1})]==[2,3,4]


def test_sharing_requires_both_stricter_limits():
    assert dispatch.eligible_devices([gpu(1,50,12288,1)],{1})
    assert not dispatch.eligible_devices([gpu(1,50,12287,1)],{1})
    assert not dispatch.eligible_devices([gpu(1,50,12288,2)],{1})


def test_snapshot_counts_registered_and_pending_workers_once(monkeypatch):
    outputs=iter(['1, GPU-one, 100, 9000\n2, GPU-two, 99, 16000\n',
                  'GPU-one, 11\nGPU-one, 12\nGPU-two, 21\n'])
    monkeypatch.setattr(dispatch.subprocess,'check_output',lambda *a,**kw:next(outputs))
    class Process:
        pid=13
    devices=dispatch.snapshot({11:{'gpu':1},13:{'gpu':1},22:{'gpu':2}},
                              {0:(Process(),1,None)})
    assert devices[0]['total_processes']==3
    assert devices[0]['pending_pids']==[13]
    assert devices[1]['total_processes']==2
    assert [g['gpu'] for g in dispatch.eligible_devices(devices,set())]==[2]

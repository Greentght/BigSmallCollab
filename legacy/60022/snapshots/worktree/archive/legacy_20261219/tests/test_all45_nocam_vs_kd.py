"""Architecture, exact folding, detach/RNG, identity, resource and reporting gates."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'
import copy
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from collab.all45_nocam_vs_kd import receiver, teacher_probe, take, fold, ensemble_scores, NeuroGPTProbe
from collab.direct_fc_kd import DirectFCKDLoss, effective_kd_weight, student_objective
from collab.window_class_cam_kd import WindowClassCAMKDLoss
from experiments.bidir import all45_nocam_vs_kd_protocol as p
from experiments.bidir.queue_all45_nocam_vs_kd import allocation
from experiments.bidir.report_all45_nocam_vs_kd import aggregate, paired

torch.set_num_threads(1)
if torch.get_num_interop_threads()!=1:
    torch.set_num_interop_threads(1)


def small(name,channels,classes):
    if name=='adfcnn':
        from models.adfcnn.adfcnn import ADFCNN_Net
        return ADFCNN_Net(channels,1000,classes)
    from experiments.bidir.ce_rng_replay import adapter
    return adapter(name,'BNCI2014001',channels,torch.device('cpu')).build(classes)


@pytest.mark.parametrize('architecture',p.STUDENTS)
@pytest.mark.parametrize('kind',('cam','aux'))
@pytest.mark.parametrize('dataset,channels,classes', [('BNCI2014001',22,2),('BNCI2014001-4',22,4),('BNCI2014004',3,2),('BNCI2015001',13,2),('AlexMI',16,2)])
def test_native_folding(architecture,kind,dataset,channels,classes):
    torch.manual_seed(17)
    model = small(architecture,channels,classes).eval()
    before = torch.get_rng_state().clone()
    head = receiver(model,architecture,kind,classes,910673).eval()
    assert torch.equal(before,torch.get_rng_state())
    x = torch.randn(3,channels,1000)
    if architecture=='ifnet':
        from models.ifnet.ifnet import apply_filter_bank
        x = torch.from_numpy(apply_filter_bank(x.numpy())).float()
    # Constrained convolutional backbone weights are materialized by the first forward.
    model(x)
    with torch.no_grad():
        native = model(x)
        aux,maps = take(head,len(x))
        if kind=='cam':
            assert maps.ndim==3 and maps.shape[:2]==(3,classes)
            assert F.adaptive_avg_pool1d(maps,4).shape==(3,classes,4)
            # Native 1000-sample feature steps, including AlexMI's frozen padding.
            expected = {'ifnet':8,'eegnet':31,'adfcnn':69}
            assert maps.shape[-1]==expected[architecture]
        snapshot = {k:v.clone() for k,v in model.state_dict().items()}
        merged = fold(model,head,architecture,kind,.5)
        assert all(torch.equal(v,model.state_dict()[k]) for k,v in snapshot.items())
        actual = merged(x)
        expected = ensemble_scores(native,aux,architecture,.5)
        assert float((actual-expected).abs().max())<1e-4
        assert torch.equal(actual.argmax(-1),expected.argmax(-1))
        assert sum(v.numel() for v in merged.parameters())==sum(v.numel() for v in model.parameters())
        assert [type(m) for m in model.modules()]==[type(m) for m in merged.modules()]
        assert [(k,v.shape) for k,v in model.state_dict().items()]==[(k,v.shape) for k,v in merged.state_dict().items()]
        assert all(not m._forward_hooks and not m._forward_pre_hooks for m in merged.modules())
    head.close()


@pytest.mark.parametrize('architecture',p.STUDENTS)
@pytest.mark.parametrize('kind',('cam','aux'))
def test_zero_kd_no_aux_gradient_and_native_step(architecture,kind):
    model = small(architecture,3,2)
    reference = copy.deepcopy(model)
    head = receiver(model,architecture,kind,2,44)
    x,y = torch.randn(4,3,1000),torch.tensor([0,1,0,1])
    if architecture=='ifnet':
        from models.ifnet.ifnet import apply_filter_bank
        x = torch.from_numpy(apply_filter_bank(x.numpy())).float()
    native_opt = torch.optim.AdamW(reference.parameters(),lr=.001)
    opt = torch.optim.AdamW(list(model.parameters())+list(head.parameters()),lr=.001)
    before = {k:v.clone() for k,v in head.state_dict().items()}
    rng = torch.get_rng_state()
    native = model(x)
    aux,maps = take(head,len(x))
    main = F.cross_entropy(native,y)
    kd = DirectFCKDLoss(4,True)(aux,torch.randn_like(aux))[0]
    loss = student_objective(main,kd,0.)
    assert loss is main
    loss.backward()
    assert all(v.grad is None for v in head.parameters())
    torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(head.parameters()),1.)
    opt.step()
    torch.set_rng_state(rng)
    F.cross_entropy(reference(x),y).backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(),1.)
    native_opt.step()
    assert all(torch.equal(v,reference.state_dict()[k]) for k,v in model.state_dict().items())
    assert all(torch.equal(v,head.state_dict()[k]) for k,v in before.items())
    head.close()


def test_neurogpt_probe_exact_chunks_detached_and_rng():
    from models.neurogpt.neurogpt import NeuroGPTClassifier
    model = NeuroGPTClassifier(4,3)
    cpu = torch.get_rng_state().clone()
    probe = NeuroGPTProbe(model,4,73)
    assert torch.equal(cpu,torch.get_rng_state())
    model(torch.randn(2,3,1000))
    assert probe._feature.shape==(4,27,40) and not probe._feature.requires_grad
    value = probe._feature.reshape(2,2,27,40).flatten(1,2).transpose(1,2)
    expected = probe.readout(value.detach())
    z,maps = probe.take(2)
    torch.testing.assert_close(maps,expected,rtol=0,atol=0)
    F.cross_entropy(z,torch.tensor([0,1])).backward()
    assert all(v.grad is None for v in model.parameters())
    assert probe.readout.weight.grad is not None
    probe._feature = torch.randn(2,27,40)
    with pytest.raises(ValueError):
        probe.take(2)
    probe.close()


def test_adfcnn_native_normalization_is_required():
    main = torch.tensor([[2.,-1.],[.2,.6]])
    aux = torch.tensor([[.4,.7],[.8,-.1]])
    expected = F.log_softmax((main+aux)/2,dim=1)
    actual = ensemble_scores(F.log_softmax(main,dim=1),aux,'adfcnn')
    torch.testing.assert_close(actual,expected)
    assert not torch.allclose(actual,(F.log_softmax(main,dim=1)+aux)/2)


def test_matrix_counts_order_and_parity_coverage():
    jobs = p.all_jobs()
    assert len(jobs)==3807
    assert len({tuple(j.values()) for j in jobs})==3807
    for arm in p.ARMS:
        subset = [j for j in jobs if j['arm']==arm]
        assert len(subset)==1269
        assert sum((j['pair'],j['dataset']) in p.REUSE_CASES for j in subset)==81
    assert len([j for j in jobs if (j['pair'],j['dataset']) not in p.REUSE_CASES])==3564
    assert [j['pair'].split('_')[0] for j in jobs]==sorted([j['pair'].split('_')[0] for j in jobs],key=p.TEACHERS.index)
    assert [j['arm'] for j in jobs[:3]]==list(p.ARMS)
    parity = p.parity_jobs()
    assert len(parity)==27
    assert {j['dataset'] for j in parity}==set(p.DATASETS)
    assert len({j['pair'] for j in parity})==9
    with pytest.raises(ValueError):
        p.job('neurogpt_adfcnn','AlexMI',p.ARMS[0],8,666)


def test_resource_accounting_own_uid_and_strict_idle():
    uid = os.getuid()
    lookup = lambda pid: uid if pid in (104, 105, 106, 107, 108, 109, 110, 111) else (None if pid == 999 else uid + 1)
    records = [dict(gpu=0,free_mb=24256,utilization_percent=0,pids=[]),
               dict(gpu=1,free_mb=22506,utilization_percent=0,pids=[101,102,103]),
               dict(gpu=2,free_mb=23000,utilization_percent=1,pids=[105]),
               dict(gpu=3,free_mb=22000,utilization_percent=50,pids=[106]),
               dict(gpu=4,free_mb=24000,utilization_percent=0,pids=[999])]
    # Other users' GPUs and unknown-PID GPUs are strictly excluded; idle GPUs sort before own-occupied GPUs.
    own, choices = allocation(records,{},8,lookup,max_per_gpu=2,own_active_count=0,own_workers_limit=6)
    assert own == 2 and [r['gpu'] for r in choices] == [0, 2, 3]
    # Strict single-per-GPU mode still blocks occupied/reserved GPU 0.
    assert allocation(records[:2],{104:dict(gpu=0)},4,lookup,max_per_gpu=1)[1] == []
    # Up to max_per_gpu=2 own workers can share a low-util own-only GPU; 3rd is blocked.
    own, choices = allocation(records,{104:dict(gpu=0), 107:dict(gpu=2)},8,lookup,max_per_gpu=2,own_active_count=2,own_workers_limit=6)
    assert own == 4 and [r['gpu'] for r in choices] == [0, 3]
    # Threshold checks: free_mb < 12000 or util > 75% excluded.
    assert allocation([dict(gpu=0,free_mb=11999,utilization_percent=0,pids=[])],{},8,lookup)[1] == []
    assert allocation([dict(gpu=0,free_mb=24256,utilization_percent=76,pids=[])],{},8,lookup)[1] == []
    # Queue worker cap (6) and host own-UID cap (8) both strictly enforced.
    assert allocation(records,{},8,lookup,max_per_gpu=2,own_active_count=6,own_workers_limit=6)[1] == []
    six_active = {104+i: dict(gpu=i%2) for i in range(6)}
    six_active.pop(105, None); six_active.pop(106, None)
    six_active.update({110: dict(gpu=0), 111: dict(gpu=0)})
    assert allocation(records,six_active,8,lookup,max_per_gpu=2,own_active_count=4,own_workers_limit=6)[0] == 8
    assert allocation(records,six_active,8,lookup,max_per_gpu=2,own_active_count=4,own_workers_limit=6)[1] == []


def test_subject_seed_aggregation_and_paired_ci():
    rows = [dict(subject=s,seed=z,accuracy=float(s+z-666),balanced_accuracy=float(2*s+z-666)) for s in range(8) for z in p.SEEDS]
    base = [dict(r,accuracy=r['accuracy']-r['subject']) for r in rows]
    assert aggregate(rows,8)==dict(accuracy=4.5,balanced_accuracy=8.)
    assert aggregate(rows[:-1],8) is None
    with pytest.raises(ValueError):
        aggregate(rows+[rows[0]],8)
    d = paired(rows,base,8,'accuracy')
    assert d['mean']==3.5 and (d['positive'],d['zero'],d['negative'])==(7,1,0)
    assert d['ci95'][0]<3.5<d['ci95'][1]
    assert paired(rows[:-1],base,8,'accuracy') is None


def test_historical_loss_semantics_and_schedule():
    teacher = torch.randn(3,4,54,requires_grad=True)
    student = torch.randn(3,4,2,requires_grad=True)
    loss,_ = WindowClassCAMKDLoss(4,4,True)(teacher,student)
    loss.backward()
    assert teacher.grad is None and student.grad is not None
    trial_teacher = torch.randn(3,4,requires_grad=True)
    trial_student = torch.randn(3,4,requires_grad=True)
    loss,_ = DirectFCKDLoss(4,True)(trial_student,trial_teacher)
    loss.backward()
    assert trial_teacher.grad is None
    assert [effective_kd_weight(i) for i in (1,10,11,20,100)]==[0.,0.,.05,.5,.5]


def test_external_and_real_report_paths():
    assert str(p.ROOT).startswith('/data1/llx/BigSmallcollab/results/bidir/')
    assert p.REPORT==Path('/home/lixinli/BigSmallCollab/results/all45_nocam_vs_kd_100_v1')
    assert not p.REPORT.parent.is_symlink()


@pytest.mark.parametrize('architecture',p.STUDENTS)
@pytest.mark.parametrize('kind',('cam','aux'))
def test_profiled_native_and_folded_flops_identical(architecture,kind):
    model = small(architecture,3,2).eval()
    head = receiver(model,architecture,kind,2,77).eval()
    x = torch.randn(2,6 if architecture=='ifnet' else 3,1000)
    with torch.no_grad():
        model(x)
    merged = fold(model,head,architecture,kind)
    head.close()
    def flops(value):
        with torch.no_grad(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
            value(x)
        return sum(e.flops for e in prof.key_averages())
    assert flops(model)>0
    assert flops(merged)==flops(model)


def test_adfcnn_raw_conv_logits_fold_literally():
    from collab.all45_nocam_vs_kd import classifier
    for kind in ('cam','aux'):
        model=small('adfcnn',16,2).eval()
        head=receiver(model,'adfcnn',kind,2,88).eval()
        x=torch.randn(3,16,1000)
        with torch.no_grad():
            model(x)
            merged=fold(model,head,'adfcnn',kind)
            raw={}
            a=classifier(model,'adfcnn').register_forward_hook(lambda _m,_x,z: raw.update(main=z.flatten(1)))
            b=classifier(merged,'adfcnn').register_forward_hook(lambda _m,_x,z: raw.update(folded=z.flatten(1)))
            original=model(x)
            aux,_=take(head,3)
            actual=merged(x)
            expected=(raw['main']+aux)/2
            assert float((raw['folded']-expected).abs().max())<1e-4
            torch.testing.assert_close(actual,F.log_softmax(expected,dim=1),atol=1e-5,rtol=1e-5)
            assert torch.equal(actual.argmax(1),expected.argmax(1))
            a.remove(); b.remove(); head.close()

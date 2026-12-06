"""Numerical, causal-scope, storage, parity and resume regression controls."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import copy
import ast
import json
import types
import numpy as np
import pytest
from diagnostics import wcc_step2_metrics as m
torch=m.configure_torch()
from diagnostics import wcc_nocam_folded_step2_mechanisms as s
from diagnostics import wcc_step2_analysis as a
from diagnostics import wcc_step2_report as r


def test_probability_metrics():
    z=np.zeros((4,2));y=np.array([0,1,0,1])
    score=m.scores(z,y)
    assert score['accuracy']==50 and score['ece']==0
    assert score['nll']==pytest.approx(np.log(2))
    assert score['brier']==.5
    with pytest.raises(ValueError):m.scores(np.array([[np.nan,0]]),np.array([0]))


def test_empty_quadrants_are_not_zero():
    z=np.array([[2.,0],[0.,2.]])
    rows=m.rescue_quadrants(z,z,np.array([0,1]))
    assert rows[0]['count']==2
    assert rows[1]['count']==0 and rows[1]['main_margin'] is None


def test_scale_uses_only_calibration():
    x=np.array([[-1.,1.],[2.,-2.]])
    assert m.calibration_scale(x,4*x)==.25
    with pytest.raises(ValueError):m.calibration_scale(x,np.zeros_like(x))


def test_cancellation_and_weight_dc_ac():
    stable=np.ones((3,2,4));cancel=stable.copy();cancel[:,:,1::2]=-1
    assert m.temporal_geometry(stable)['cancellation_ratio']==1
    assert m.temporal_geometry(cancel)['cancellation_ratio']==0
    assert m.weight_energy(stable)['dc_fraction']==1
    assert m.weight_energy(cancel)['ac_fraction']==1


def test_cka_invariances():
    x=np.random.default_rng(1).normal(size=(12,5))
    assert m.linear_cka(x,3*x+10)==pytest.approx(1)
    assert m.linear_cka(np.zeros_like(x),x) is None


def test_ig_nonzero_baseline_completeness():
    x=torch.tensor([[[1.,2.],[3.,4.]]]);baseline=torch.ones_like(x)*.7
    weights=torch.tensor([[[2.,-1.],[.5,3.]]])
    def forward(v):
        z=(v*weights).flatten(1).sum(1)
        return torch.stack([z,-z],dim=1)
    attr,res=m.integrated_gradients(forward,x,baseline,torch.tensor([0]),20)
    assert torch.allclose(attr,(x-baseline)*weights,atol=2e-6)
    assert res.abs().max()<2e-6


def test_phase_magnitude_and_out_of_band():
    x=np.random.default_rng(0).normal(size=(3,22,1000))
    changed=m.phase_scramble(x,250,(8,13),666)
    fx,fy=np.fft.rfft(x),np.fft.rfft(changed)
    assert np.max(np.abs(abs(fx)-abs(fy)))<1e-10
    freq=np.fft.rfftfreq(1000,1/250);outside=(freq<8)|(freq>=13)
    assert np.allclose(fx[...,outside],fy[...,outside],atol=1e-10)
    assert not np.allclose(changed,x)
    assert np.array_equal(changed,m.phase_scramble(x,250,(8,13),666))


def test_bandstop_suppresses_band():
    time=np.arange(1000)/250
    x=np.sin(2*np.pi*10*time)+np.sin(2*np.pi*25*time)
    y=m.bandstop(x,250,(8,13));fx=abs(np.fft.rfft(x));fy=abs(np.fft.rfft(y))
    assert fy[40]<fx[40]*.1
    assert fy[100]>fx[100]*.8


def test_auc_and_subject_ci():
    assert m.curve_auc([0,11,22],[100,50,0])==50
    x=np.tile([60.,70.,80.],(9,1))
    assert m.subject_summary(x)['mean']==70
    assert m.subject_summary(x)['ci95_low']==70
    with pytest.raises(ValueError):m.subject_summary(x[:8])


def test_window_replacement_uses_matching_mean_waveform():
    raw=np.ones((3,22,1000));baseline=np.arange(1000)[None,None,:].repeat(22,axis=1)
    changed=a.occlude_window(raw,baseline,2)
    assert np.array_equal(changed[:,:,:500],raw[:,:,:500])
    assert np.array_equal(changed[:,:,750:],raw[:,:,750:])
    assert np.all(changed[:,:,500:750]==baseline[:,:,500:750])
    assert np.all(raw==1)


@pytest.mark.parametrize('field',['prediction','label','uid','duplicate'])
def test_parity_is_terminal(field):
    uid=np.array(['a','b']);y=np.array([0,1]);p=y.copy()
    v,u,q=uid.copy(),y.copy(),p.copy()
    if field=='prediction':q[0]=1
    if field=='label':u[0]=1
    if field=='uid':v=v[::-1]
    if field=='duplicate':v[:]='a'
    with pytest.raises(ValueError,match='Parity mismatch'):
        m.verify_predictions(v,u,q,uid,y,p)


def test_all_prediction_heads_checked(tmp_path):
    args=dict(uids=np.array(['a','b']),y=np.array([0,1]),small=np.array([0,1]),aux=np.array([1,0]))
    np.savez(tmp_path/'reference.npz',**args);np.savez(tmp_path/'actual.npz',**args)
    assert len(s.parity_file(tmp_path/'actual.npz',tmp_path/'reference.npz'))==2
    args['aux'][0]=0;np.savez(tmp_path/'actual.npz',**args)
    with pytest.raises(ValueError):s.parity_file(tmp_path/'actual.npz',tmp_path/'reference.npz')


def test_dispatch_policy():
    rows=[dict(gpu=6,utilization_percent=0,free_mb=24000,pids=[11,12,13]),
          dict(gpu=7,utilization_percent=100,free_mb=24000,pids=[20,21]),
          dict(gpu=8,utilization_percent=100,free_mb=24000,pids=[30,31,32]),
          dict(gpu=9,utilization_percent=0,free_mb=8191,pids=[])]
    assert [v['gpu'] for v in s.eligible(rows,{},0)]==[6,7]
    assert [v['gpu'] for v in s.eligible(rows,{99:dict(gpu=6)},1)]==[7]
    assert s.eligible(rows,{},10)==[]
    assert s.eligible([dict(rows[0],utilization_percent=None)],{},0)==[]


@pytest.mark.parametrize('field,value',[('extra_inference_flops',None),('max_abs_logit_diff',1e-4),
    ('max_abs_logit_diff',float('nan')),('extra_parameters',1),('hooks',1)])
def test_folding_metadata_requires_explicit_finite_zero_cost(field,value):
    row=dict(max_abs_logit_diff=1e-6,differing_predictions=0,extra_parameters=0,
        extra_inference_flops=0,hooks=0,native_module_types_preserved=True)
    s.verify_folding(row);row[field]=value
    with pytest.raises(ValueError,match='Native folding'):s.verify_folding(row)


def test_native_folding_both_architectures():
    from models.ifnet.ifnet import IFNet
    from models.eegnet.residual_eegnet import ResidualEEGNet
    from collab.all45_nocam_vs_kd import receiver,take,fold
    for name,model,channels in [('ifnet',IFNet(22,1000,2,use_filter_bank=True),44),
                                ('eegnet',ResidualEEGNet(22,1000,2),22)]:
        model.eval();x=torch.randn(3,channels,1000)
        for kind in ('cam','aux'):
            head=receiver(model,name,kind,2,123).eval()
            with torch.no_grad():
                z=model(x);aux,_=take(head,3);native=fold(model,head,name,kind,.5);merged=native(x)
            assert float((merged-(z+aux)/2).abs().max())<1e-4
            assert torch.equal(merged.argmax(1),((z+aux)/2).argmax(1))
            assert sum(p.numel() for p in model.parameters())==sum(p.numel() for p in native.parameters())
            assert [type(v) for v in model.modules()]==[type(v) for v in native.modules()]
            assert not any(v._forward_hooks or v._forward_pre_hooks for v in native.modules())
            head.close()


def test_native_preprocessor_adjoint():
    from models.ifnet.adapter import IFNetAdapter
    adapter=IFNetAdapter(device='cpu',use_filter_bank=True,sample_rate=250)
    pre=a.RawPreprocessor(adapter,'ifnet',torch.device('cpu'))
    x=torch.randn(2,22,1000,requires_grad=True)
    y=pre(x);direction=torch.randn_like(y);(y*direction).sum().backward()
    delta=torch.randn_like(x)
    # Dot-product identity for the exact native linear filter-bank transform.
    lhs=float((pre(delta)*direction).sum());rhs=float((delta*x.grad).sum())
    assert lhs==pytest.approx(rhs,rel=2e-5,abs=2e-4)


def test_teacher_car_resampling_adjoint():
    from models.cbramod.adapter import CBraModAdapter
    adapter=CBraModAdapter(device='cpu',lr=.001,epochs=100,weight_decay=.01,batch_size=16,
        dropout=.1,scale=100.,label_smoothing=0.,target_fs=200,norm_method='car',
        apply_EA=False,warmup_epochs=0,min_lr=0.)
    pre=a.RawPreprocessor(adapter,'cbramod',torch.device('cpu'))
    x=torch.randn(2,22,1000,requires_grad=True);y=pre(x);direction=torch.randn_like(y)
    (y*direction).sum().backward();delta=torch.randn_like(x)
    lhs=float((pre(delta)*direction).sum());rhs=float((delta*x.grad).sum())
    assert lhs==pytest.approx(rhs,rel=3e-5,abs=2e-5)


def test_prune_requires_final_completion():
    with pytest.raises(ValueError,match='complete exact cohort'):
        r.prune_replay_checkpoints([],dict(status='partial',differing_predictions=0))


def test_publication_figure_pair_and_pixel_verification(tmp_path,monkeypatch):
    monkeypatch.setattr(r,'require_report_output',lambda path:path)
    fig,ax=r.plt.subplots(figsize=(8,6));ax.plot([0,1],[0,1])
    result=r.save_figure(fig,tmp_path,'test_figure')
    assert (result['width'],result['height'])==(2400,1800)
    assert all(abs(v-300)<1 for v in result['dpi'])
    assert result['png']['bytes']>1000 and result['pdf']['bytes']>1000


def test_all_five_figure_panels(tmp_path,monkeypatch):
    """Synthetic full cohort catches incomplete panels before expensive export."""
    monkeypatch.setattr(r,'require_report_output',lambda path:path)
    from data.channels import BNCI2014001_chn_names
    (tmp_path/'inventory.json').write_text(json.dumps(dict(channels=BNCI2014001_chn_names)))
    groups=[]
    for pair,ds in s.CELLS:
        for subject in range(9):
            for seed in s.SEEDS:
                group=dict(pair=pair,dataset=ds,subject=subject,seed=seed,
                    **{section:[] for section in r.SECTIONS})
                for arm in r.ARMS:
                    group['confidence'].append(dict(arm=arm,kind='scores',split='test',accuracy=70+subject*.1,ece=.1,nll=.5,brier=.3))
                    group['representation'].append(dict(arm=arm,kind='backbone',cka_teacher=.7,cka_ce=.6))
                    group['neurophysiology'].append(dict(arm=arm,kind='spatial_ig',ig_absolute_channel_mean=list(np.linspace(.1,1,22))))
                    for band,_,_ in a.BANDS:
                        for intervention in ('bandstop','phase_scramble'):
                            group['neurophysiology'].append(dict(arm=arm,kind='spectral',band=band,intervention=intervention,accuracy_drop_pp=2.))
                    for window in range(4):
                        group['temporal'].append(dict(arm=arm,kind='occlusion',window=window,accuracy_drop_pp=2.))
                    for shift in a.SHIFTS:
                        group['temporal'].append(dict(arm=arm,kind='shift',shift_ms=shift,accuracy_drop_pp=abs(shift)/100))
                    group['faithfulness'].append(dict(arm=arm,kind='faithfulness',faithfulness_gap=3.,randomized_gap=1.))
                for arm in ('Student CE','WCC Folded'):
                    group['geometry'].append(dict(arm=arm,kind='features',split='test',cancellation_ratio=.6))
                group['geometry'] += [dict(arm='WCC Folded',kind='weights',split='weights',dc_fraction=.4),
                    dict(arm='WCC Folded',kind='weight_contrast',split='weights',weight_cosine=.3)]
                group['neurophysiology'].append(dict(arm='WCC Folded',kind='haufe',haufe_sensor_rms=list(np.linspace(.2,.6,22))))
                for arm in ('WCC Main','Aux-FC Main'):
                    for alpha in np.linspace(0,1,11):
                        group['confidence'].append(dict(arm=arm,kind='alpha_curve',split='test',alpha=float(alpha),accuracy=70+alpha))
                for quadrant in ('main_only','aux_only'):
                    group['confidence'].append(dict(arm='WCC Main',kind='quadrant',split='test',quadrant=quadrant,main_margin=2.,aux_margin=1.))
                group['embeddings']={'WCC Folded':np.random.default_rng(subject).normal(size=(40,2)).tolist()}
                group['embedding_labels']=[i%2 for i in range(40)]
                groups.append(group)
    result=r.figures(groups,tmp_path,{section:r.flattened(groups,section) for section in r.SECTIONS})
    assert set(result)==set(r.FIGURES)
    assert all(v['width']==4200 and v['height']>=2400 for v in result.values())


def test_resume_skips_before_loading_missing_checkpoints(monkeypatch):
    monkeypatch.setattr(s,'validated_record',lambda *args:True)
    monkeypatch.setattr(s.os,'getpriority',lambda *args:10)
    monkeypatch.setattr(s,'reproduce',lambda *args:pytest.fail('Completed result was retrained'))
    s.worker('cbramod_ifnet','BNCI2014001',0,666,0)


def test_storage_and_reject_unsealed_result(tmp_path,monkeypatch):
    monkeypatch.setattr(s,'ARTIFACT',tmp_path)
    p=s.records_path('cbramod_ifnet','BNCI2014001',0,666)
    assert p.is_relative_to(tmp_path)
    p.parent.mkdir(parents=True);p.write_text('{}')
    with pytest.raises(ValueError,match='Unsealed'):s.validated_record('cbramod_ifnet','BNCI2014001',0,666)


def test_summary_rejects_duplicate_or_incomplete():
    rows=[dict(subject=s,seed=z,value=float(s+z),arm='CE') for s in range(9) for z in (666,667,668)]
    assert r.estimate(rows,'value',arm='CE')['n_subjects']==9
    assert r.estimate(rows[:-1],'value',arm='CE')['optional_incomplete']
    with pytest.raises(ValueError,match='Duplicate'):r.estimate(rows+rows[:1],'value',arm='CE')


def test_cpu_budget():
    assert torch.get_num_threads()==torch.get_num_interop_threads()==1
    assert all(os.environ[k]=='1' for k in m.THREAD_KEYS)
    with pytest.raises(ValueError):torch.set_num_interop_threads(2)


def test_replay_instrumentation_preserves_student_computation():
    source='''
def run_job(replayed):
    order=TensorOrder()
    batches=[2,3]
    teacher=[]
    student=[]
    for rows in order.split(batches[0]):
        teacher.append(rows*2)
    for rows in order.split(batches[1]):
        student.append(rows*3)
    predictions,measured,verification={},{},{}
    return teacher,student
'''
    class TensorOrder:
        def split(self,n):return [n,n+1]
    for replay in (False,True):
        calls=[]
        namespace=dict(TensorOrder=TensorOrder,_step2_replay=lambda state:replay,
            _step2_record_teacher=lambda state:calls.append('teacher'),
            _step2_capture=lambda state:calls.append('capture'))
        tree=s.ReplayInstrumentation().visit(ast.parse(source));ast.fix_missing_locations(tree)
        exec(compile(tree,'<test>','exec'),namespace)
        teacher,student=namespace['run_job'](replay)
        assert student==[9,12]
        assert teacher==([] if replay else [4,6])
        assert calls==(['capture'] if replay else ['teacher','capture'])

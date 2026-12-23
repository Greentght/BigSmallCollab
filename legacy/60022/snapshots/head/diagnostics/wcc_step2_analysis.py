"""Checkpoint analyses. All learned controls use calibration data exclusively."""
from __future__ import annotations
from diagnostics import wcc_step2_metrics as m
torch=m.configure_torch()
import copy
import time
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score,davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from sklearn.manifold import TSNE
from collab.all45_nocam_vs_kd import receiver,take,fold,classifier
from experiments.bidir import fixed_fewshot as f
from experiments.bidir.ce_rng_replay import build

BANDS=(('delta_theta',1,8),('mu',8,13),('low_beta',13,20),('high_beta',20,30),('gamma',30,40))
SHIFTS=(-400,-200,-100,-50,0,50,100,200,400)


def occlude_window(raw,baseline,window,fs=250):
    """Replace only the matching baseline-waveform interval."""
    if window not in range(4) or np.shape(baseline)!=(1,raw.shape[1],raw.shape[2]):
        raise ValueError('Expected calibration-mean waveform and one of four 1s windows')
    changed=raw.copy();sl=slice(window*fs,(window+1)*fs)
    changed[:,:,sl]=baseline[:,:,sl]
    return changed


class RawPreprocessor:
    """Exact native forward and linear adjoint to raw EEG for IG.

    Recover temporal matrices from impulses through the existing SciPy/MNE
    implementation. CAR is handled explicitly in the adjoint. No surrogate
    preprocessing is used for predictions. EA is refused because it is nonlinear.
    """
    def __init__(self,adapter,name,device):
        self.adapter,self.name,self.device=adapter,name,device
        self.matrix=None
        self.car=str(adapter.cfg.get('norm_method','none')).lower()=='car'
        if adapter.cfg.get('apply_EA',False):
            raise ValueError('IG requires a validated EA derivative; not supported')

    def prepare_adjoint(self):
        if self.matrix is not None:
            return
        if self.name=='eegnet':
            self.matrix=False
            return
        # Disable CAR only for construction of the shared temporal transform.
        old=self.adapter.cfg.get('norm_method')
        self.adapter.cfg['norm_method']=None
        try:
            impulse=np.eye(1000,dtype=np.float32)[:,None,:]
            response=self.adapter.preprocess(impulse).numpy()
        finally:
            self.adapter.cfg['norm_method']=old
        # IFNet: [input_time,2,output_time]; teacher: [input_time,1,4,200].
        response=response.reshape(1000,response.shape[1],-1)
        self.matrix=torch.as_tensor(response.transpose(1,2,0).copy(),device=self.device)

    def __call__(self,x):
        owner=self
        class ExactNative(torch.autograd.Function):
            @staticmethod
            def forward(ctx,value):
                ctx.raw_shape=value.shape
                return owner.adapter.preprocess(value.detach().cpu().numpy()).to(value.device)
            @staticmethod
            def backward(ctx,gradient):
                owner.prepare_adjoint()
                if owner.matrix is False:
                    return gradient.reshape(ctx.raw_shape)
                batch,channels,_=ctx.raw_shape
                if owner.name=='ifnet':
                    bands=owner.matrix.shape[0]
                    g=gradient.reshape(batch,bands,channels,-1)
                    result=torch.einsum('nbct,btq->ncq',g,owner.matrix)
                else:
                    g=gradient.reshape(batch,channels,-1)
                    if owner.car:
                        g=g-g.mean(1,keepdim=True)
                    result=g@owner.matrix[0]
                return result
        return ExactNative.apply(x)


class View:
    def __init__(self,adapter,model,name,device,head=None,kind='main',preprocessor=None):
        self.adapter,self.model,self.name,self.device=adapter,model.eval(),name,device
        self.head,self.kind=head,kind
        self.raw=preprocessor or RawPreprocessor(adapter,name,device)
        self.batch=int(adapter.cfg.get('batch_size',16))

    def native(self,x):
        z=self.adapter.forward(self.model,x)[1]
        if self.head is not None:
            auxiliary,_=take(self.head,len(x))
            if self.kind=='aux':
                return auxiliary
        return z

    def forward(self,x):
        return self.native(self.raw(x))

    def predict(self,raw):
        output=[]
        with torch.no_grad():
            # Preprocess all rows in one call, exactly as benchmark inference.
            x=self.adapter.preprocess(raw)
            for chunk in x.split(self.batch):
                output.append(self.native(chunk.to(self.device)).cpu().numpy())
        return np.concatenate(output)


def features(adapter,model,name,raw,batch,device):
    layer=getattr(model,{'ifnet':'stem','eegnet':'pooling3','cbramod':'backbone'}[name])
    captured=[]
    handle=layer.register_forward_hook(lambda module,args,value:captured.append(value.detach().cpu().numpy()))
    flat,logits=[],[]
    try:
        with torch.no_grad():
            for x in adapter.preprocess(raw).split(batch):
                feat,z=adapter.forward(model,x.to(device))
                flat.append(feat.cpu().numpy());logits.append(z.cpu().numpy())
    finally:
        handle.remove()
    temporal=np.concatenate(captured)
    if name=='eegnet': temporal=temporal.squeeze(2)
    if name=='cbramod': temporal=temporal.transpose(0,1,3,2).reshape(len(raw),-1,4)
    return np.concatenate(flat),np.concatenate(logits),temporal


def separability(x,y):
    x=np.asarray(x,dtype=np.float64)
    unique=np.unique(y);grand=x.mean(0)
    between=sum(np.sum(y==c)*np.square(x[y==c].mean(0)-grand).sum() for c in unique)
    within=sum(np.square(x[y==c]-x[y==c].mean(0)).sum() for c in unique)
    return dict(silhouette=float(silhouette_score(x,y)),davies_bouldin=float(davies_bouldin_score(x,y)),
                fisher_ratio=float(between/within) if within>1e-12 else None)


def linear_probe(cal,test,ycal,ytest):
    scaler=StandardScaler().fit(cal)
    clf=RidgeClassifier(alpha=1.).fit(scaler.transform(cal),ycal)
    return dict(probe_accuracy=float(np.mean(clf.predict(scaler.transform(test))==ytest)*100),
                probe_alpha=1.,probe_fit='calibration_only',probe_parameter_count=int(clf.coef_.size+clf.intercept_.size))


def haufe(view,raw):
    model=view.model
    layer=model.stem.sconv.conv if view.name=='ifnet' else model.conv2
    captured=[]
    handle=layer.register_forward_pre_hook(lambda mod,args:captured.append(args[0].detach().cpu().numpy()))
    try:
        view.predict(raw)
    finally:
        handle.remove()
    x=np.concatenate(captured)
    w=layer.weight.detach().cpu().numpy()
    patterns=[];raw_patterns=[]
    if view.name=='ifnet':
        groups=layer.groups;inputs=layer.in_channels//groups;outputs=layer.out_channels//groups
        maps=[(x[:,g*inputs:(g+1)*inputs,:],w[g*outputs:(g+1)*outputs,:,0]) for g in range(groups)]
        mapping='stem.sconv.conv: grouped 1x1 spatial filter on each native filter-bank band; pre-BN output'
    else:
        maps=[(x[:,g,:,:],w[g*2:(g+1)*2,0,:,0]) for g in range(layer.groups)]
        mapping='conv2: two depthwise spatial filters per conv1+batchnorm1 temporal feature; pre-BN output'
    for data,weights in maps:
        channels=data.shape[1]
        samples=data.transpose(1,0,2).reshape(channels,-1).astype(float)
        sigma=np.cov(samples)
        output=weights@samples
        sigma_y=np.atleast_2d(np.cov(output))
        pattern=sigma@weights.T@np.linalg.pinv(sigma_y,rcond=1e-8)
        raw_patterns.append(pattern)
        norms=np.linalg.norm(pattern,axis=0,keepdims=True)
        patterns.append(pattern/np.maximum(norms,1e-12))
    pattern=np.concatenate(patterns,axis=1)
    return dict(haufe_sensor_rms=np.sqrt(np.square(pattern).mean(1)).tolist(),
                haufe_signed_patterns=np.concatenate(raw_patterns,axis=1).tolist(),
                haufe_normalized_signed_patterns=pattern.tolist(),
                haufe_mapping=mapping,haufe_covariance='calibration spatial-layer input and linear output; full output covariance pseudoinverse rcond=1e-8',
                haufe_filters=int(pattern.shape[1]))


def channel_ig(view,raw,baseline,y):
    started=time.monotonic()
    importance=np.zeros(raw.shape[1]);class_importance={int(c):np.zeros(raw.shape[1]) for c in np.unique(y)}
    counts={int(c):0 for c in np.unique(y)}
    residuals=[]
    for start in range(0,len(raw),view.batch):
        x=torch.as_tensor(raw[start:start+view.batch],device=view.device)
        # Fixed unperturbed predicted class; deletion ordering uses no test label.
        target=torch.as_tensor(view.predict(raw[start:start+view.batch]).argmax(1),dtype=torch.long,device=view.device)
        attr,residual=m.integrated_gradients(view.forward,x,
            torch.as_tensor(baseline,device=view.device),target,steps=20)
        per_trial=attr.abs().sum(-1).cpu().numpy()
        importance+=per_trial.sum(0)
        for c in class_importance:
            mask=y[start:start+view.batch]==c
            class_importance[c]+=per_trial[mask].sum(0);counts[c]+=int(mask.sum())
        residuals.extend(residual.cpu().numpy().tolist())
    class_importance={str(c):(value/max(1,counts[c])).tolist() for c,value in class_importance.items()}
    return importance/len(raw),dict(ig_absolute_channel_mean=(importance/len(raw)).tolist(),
        ig_class_channel_mean=class_importance,ig_target='unperturbed_predicted_class_logit, fixed over integration path',
        ig_steps=20,ig_evaluations=21,ig_completeness_mean_abs=float(np.mean(np.abs(residuals))),
        ig_completeness_max_abs=float(np.max(np.abs(residuals))),ig_seconds=time.monotonic()-started)


def deletion(view,raw,baseline,y,importance,seed):
    orders=dict(morf=np.argsort(-importance,kind='stable'),lerf=np.argsort(importance,kind='stable'),
                random=np.random.default_rng(seed).permutation(raw.shape[1]))
    rows=[];auc={}
    # Baseline channel means are constants computed from calibration only.
    for name,order in orders.items():
        accuracy=[]
        for k in range(0,23,2):
            masked=raw.copy();masked[:,order[:k],:]=baseline[:,order[:k],:]
            accuracy.append(float(np.mean(view.predict(masked).argmax(1)==y)*100))
        auc[name+'_auc']=m.curve_auc(np.arange(0,23,2),accuracy)
        rows.append(dict(order=name,k=list(range(0,23,2)),accuracy=accuracy))
    auc['faithfulness_gap']=auc['lerf_auc']-auc['morf_auc']
    return dict(**auc,curves=rows,auc_units='Accuracy (%) integrated over full deletion fraction 0..1')


def randomized_view(view,seed):
    # A hook owner may hold a non-leaf tensor; exclude it before deepcopy.
    memo={} if view.head is None else {id(view.head):view.head}
    model=copy.deepcopy(view.model,memo)
    for layer in model.modules():
        layer._forward_hooks.clear();layer._forward_pre_hooks.clear();layer._backward_hooks.clear()
    head=model.classifier if view.name=='cbramod' else classifier(model,view.name)
    blocks=([model.stem.tconv] if view.name=='ifnet' else
            [model.conv3_depthwise,model.conv3_pointwise] if view.name=='eegnet' else [model.backbone])
    with torch.random.fork_rng(devices=[view.device.index]):
        torch.default_generator.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        for block in [head]+blocks:
            for layer in block.modules():
                if isinstance(layer,(torch.nn.Linear,torch.nn.Conv1d,torch.nn.Conv2d)):
                    layer.reset_parameters()
    auxiliary=None
    if view.head is not None and view.kind=='aux':
        auxiliary=receiver(model,view.name,'cam',head.out_features,seed).to(view.device).eval()
    return View(view.adapter,model,view.name,view.device,auxiliary,view.kind,view.raw)


def analyze_group(pair,ds,subject,seed,gpu,checkpoints):
    from diagnostics.wcc_nocam_folded_step2_mechanisms import (frozen_matrix,ARTIFACT,REPRESENTATIVES,
        save_tensor,json_write,sha,analysis_identity,group_key)
    p,frozen=frozen_matrix();protocol=frozen['protocol'];name=pair.split('_')[1]
    device=torch.device(f'cuda:{gpu}');started=time.monotonic()
    source,split,uids,testuids=f.data_for(ds,subject,seed,protocol)
    refs=frozen['references'][p.ref_key(pair,ds,subject,seed)]['ce']
    rawcal,rawtest=split['x_cal_raw'],split['x_test_raw']
    ycal,ytest=split['y_cal'],split['y_test'];classes=len(np.unique(ycal))
    baseline=rawcal.mean(axis=0,keepdims=True).astype(np.float32)
    arrays={};views={};backbones={};geometry=[];confidence=[];representation=[];neuro=[];temporal=[];faith=[]
    student_pre=None
    for arm in ('student_ce','direct_fc_kd_gated','aux_fc_kd_folded','wcc_no_cam_folded'):
        saved=torch.load(checkpoints[arm],map_location='cpu',weights_only=False)
        adapter,model,_,_=build(name,ds,split,classes,seed,device,refs[name],protocol)
        model.load_state_dict(saved['student']);model.eval()
        if student_pre is None:student_pre=RawPreprocessor(adapter,name,device)
        view=View(adapter,model,name,device,preprocessor=student_pre)
        label={'student_ce':'Student CE','direct_fc_kd_gated':'Direct fc KD',
               'aux_fc_kd_folded':'Aux-FC Main','wcc_no_cam_folded':'WCC Main'}[arm]
        views[label]=view;backbones[label]=view
        calfeat,calz,calf=features(adapter,model,name,rawcal,view.batch,device)
        testfeat,testz,testf=features(adapter,model,name,rawtest,view.batch,device)
        arrays[label]=dict(cal_logits=calz,test_logits=testz,cal_features=calfeat,test_features=testfeat,
                           cal_temporal=calf,test_temporal=testf)
        # Independent recomputation must still match retained predictions.
        u,y,pred=p.prediction(saved['reference'],name)
        m.verify_predictions(testuids,ytest,testz.argmax(1),u,y,pred)
        expected_steps=8 if name=='ifnet' else 31
        if testf.shape[-1]!=expected_steps:
            raise ValueError('Unexpected pre-readout temporal resolution')
        for scope,feat in [('calibration',calf),('test',testf)]:
            geometry.append(dict(arm=label,kind='features',split=scope,D=feat.shape[1],T=feat.shape[-1],**m.temporal_geometry(feat)))
        for mode,cx,tx in [('mean_time',calf.mean(-1),testf.mean(-1)),('flatten',calf.reshape(len(calf),-1),testf.reshape(len(testf),-1))]:
            geometry.append(dict(arm=label,kind='linear_probe',split='test',probe=mode,**linear_probe(cx,tx,ycal,ytest)))
        weight=classifier(model,name).weight.detach().cpu().numpy().reshape(classes,testf.shape[1],-1)
        geometry.append(dict(arm=label,kind='weights',split='weights',**m.weight_energy(weight)))
        if saved['head'] is not None:
            kind='cam' if arm=='wcc_no_cam_folded' else 'aux'
            head=receiver(model,name,kind,classes,seed+910007).to(device).eval()
            head.load_state_dict(saved['head'])
            auxiliary_label='s_cam' if kind=='cam' else 'Aux-FC Aux'
            auxview=View(adapter,model,name,device,head,'aux',student_pre)
            views[auxiliary_label]=auxview
            auxcal,auxtest=auxview.predict(rawcal),auxview.predict(rawtest)
            folded_label='WCC Folded' if kind=='cam' else 'Aux-FC Folded'
            native=fold(model,head,name,kind,.5)
            foldedview=View(adapter,native,name,device,preprocessor=student_pre)
            views[folded_label]=foldedview
            foldedtest=foldedview.predict(rawtest)
            foldedcal=foldedview.predict(rawcal)
            if np.max(np.abs(foldedtest-(testz+auxtest)/2))>=1e-4 or np.any(foldedtest.argmax(1)!=((testz+auxtest)/2).argmax(1)):
                raise ValueError('Reconstructed checkpoint folding parity mismatch')
            # Match the actual saved auxiliary and literal native folded heads.
            with np.load(saved['reference'].replace('evaluation.json','predictions.npz')) as z:
                auxkey=next(name+suffix for suffix in ('_cam_aux','_aux_fc','_aux') if name+suffix in z)
                foldkey=name+('_reparam' if name+'_reparam' in z else '_folded')
                for actual,key in [(auxtest,auxkey),(foldedtest,foldkey)]:
                    m.verify_predictions(testuids,ytest,actual.argmax(1),z['uids'],z['y'],z[key])
            arrays[auxiliary_label]=dict(cal_logits=auxcal,test_logits=auxtest)
            arrays[folded_label]=dict(cal_logits=foldedcal,test_logits=foldedtest)
            for row in m.rescue_quadrants(testz,auxtest,ytest):
                confidence.append(dict(arm=label,kind='quadrant',split='test',**row))
            rms=float(np.sqrt(np.mean(auxtest.astype(float)**2))/np.sqrt(np.mean(testz.astype(float)**2)))
            confidence.append(dict(arm=label,kind='scale',split='test',rms_ratio=rms,
                margin_ratio=m.scores(auxtest,ytest)['margin']/max(m.scores(testz,ytest)['margin'],1e-12)))
            scale=m.calibration_scale(calz,auxcal)
            for scope,main,aux,y in [('calibration',calz,auxcal,ycal),('test',testz,auxtest,ytest)]:
                confidence.append(dict(arm=label,kind='scale_matched',split=scope,scale=scale,
                    diagnostic_only=True,**m.scores(.5*main+.5*scale*aux,y)))
                for alpha in np.linspace(0,1,11):
                    confidence.append(dict(arm=label,kind='alpha_curve',split=scope,alpha=float(alpha),
                        diagnostic_only=True,**m.scores((1-alpha)*main+alpha*aux,y)))
            extra=(head.readout.weight.detach().cpu().numpy()[:,:,0,None]/testf.shape[-1]
                   if kind=='cam' else head.aux_fc.weight.detach().cpu().numpy().reshape(weight.shape))
            extra=np.broadcast_to(extra,weight.shape)
            geometry.append(dict(arm=folded_label,kind='weight_contrast',split='weights',
                weight_cosine=float(np.sum(weight*extra)/(np.linalg.norm(weight)*np.linalg.norm(extra))),
                extra_main_norm_ratio=float(np.linalg.norm(extra)/np.linalg.norm(weight))))
            geometry.append(dict(arm=folded_label,kind='weights',split='weights',**m.weight_energy((weight+extra)/2)))
            for scope,cfeat in [('calibration',calf),('test',testf)]:
                geometry.append(dict(arm=folded_label,kind='features',split=scope,D=cfeat.shape[1],T=cfeat.shape[-1],**m.temporal_geometry(cfeat)))
            for alias in (auxiliary_label,folded_label):
                arrays[alias].update({key:value for key,value in arrays[label].items() if 'features' in key})
    teacher_saved=torch.load(checkpoints['wcc_no_cam_folded'],map_location='cpu',weights_only=False)
    teacher_adapter,teacher,_,_=build('cbramod',ds,split,classes,seed,device,refs['cbramod'],protocol)
    terminal=torch.load(teacher_saved['teacher_terminal'],map_location='cpu',weights_only=False)
    teacher.load_state_dict(terminal['teacher']);teacher.eval()
    teacher_view=View(teacher_adapter,teacher,'cbramod',device)
    views['Teacher CE']=teacher_view
    calfeat,calz,calf=features(teacher_adapter,teacher,'cbramod',rawcal,teacher_view.batch,device)
    testfeat,testz,testf=features(teacher_adapter,teacher,'cbramod',rawtest,teacher_view.batch,device)
    u,y,pred=p.prediction(refs['cbramod']['path'],'cbramod')
    m.verify_predictions(testuids,ytest,testz.argmax(1),u,y,pred)
    arrays['Teacher CE']=dict(cal_logits=calz,test_logits=testz,cal_features=calfeat,test_features=testfeat)
    for scope,cfeat in [('calibration',calf),('test',testf)]:
        geometry.append(dict(arm='Teacher CE',kind='features',split=scope,D=cfeat.shape[1],T=cfeat.shape[-1],**m.temporal_geometry(cfeat)))
    for arm,data in arrays.items():
        for scope,y in [('calibration',ycal),('test',ytest)]:
            confidence.append(dict(arm=arm,kind='scores',split=scope,**m.scores(data['cal_logits' if scope=='calibration' else 'test_logits'],y)))
        if 'test_features' in data:
            representation.append(dict(arm=arm,kind='backbone',
                cka_teacher=m.linear_cka(data['test_features'],testfeat),
                cka_ce=m.linear_cka(data['test_features'],arrays['Student CE']['test_features']),
                **separability(data['test_features'],ytest)))
        representation.append(dict(arm=arm,kind='logits',**separability(data['test_logits'],ytest)))
    # t-SNE is a post-hoc visualization only; fit neither diagnostics nor models on it.
    embeddings={}
    if subject in REPRESENTATIVES and seed==666:
        for arm,data in arrays.items():
            if 'test_features' in data:
                embeddings[arm]=TSNE(n_components=2,perplexity=30,random_state=666,
                    init='pca',learning_rate='auto',n_jobs=1).fit_transform(data['test_features']).tolist()
    channels=source.channels if hasattr(source,'channels') else None
    from data.channels import BNCI2014001_chn_names
    channels=BNCI2014001_chn_names
    roi=[channels.index(c.upper()) for c in ('C3','C1','Cz','C2','C4','CP3','CP1','CPz','CP2','CP4')]
    # Every arm and Teacher CE on the full cohort; expensive arm stages resume.
    selected=('Student CE','Direct fc KD','Aux-FC Folded','WCC Main','s_cam','WCC Folded','Teacher CE')
    for arm in selected:
        view=views[arm];base_accuracy=m.scores(arrays[arm]['test_logits'],ytest)['accuracy']
        print(f'analysis {pair}/{ds} s{subject} seed{seed}: {arm}',flush=True)
        stage_path=ARTIFACT/'analysis_stages'/group_key(pair,ds,subject,seed)/(arm.replace(' ','_')+'.json')
        stage_identity=dict(analysis=analysis_identity(),checkpoints={k:sha(v) for k,v in checkpoints.items()})
        if stage_path.exists():
            import json
            cached=json.loads(stage_path.read_text())
            if cached['identity']!=stage_identity:
                raise ValueError('Analysis stage identity changed')
            neuro.extend(cached['neurophysiology']);temporal.extend(cached['temporal']);faith.extend(cached['faithfulness'])
            continue
        stage_start=(len(neuro),len(temporal),len(faith))
        importance,ig=channel_ig(view,rawtest,baseline,ytest)
        concentration=float(importance[roi].sum()/max(importance.sum(),1e-12))
        lateral=[]
        for c in (0,1):
            v=np.asarray(ig['ig_class_channel_mean'][str(c)])
            contralateral,ipsilateral=(channels.index('C4'),channels.index('C3')) if c==0 else (channels.index('C3'),channels.index('C4'))
            lateral.append(float((v[contralateral]-v[ipsilateral])/max(v[contralateral]+v[ipsilateral],1e-12)))
        neuro.append(dict(arm=arm,kind='spatial_ig',roi_concentration=concentration,
            roi_enrichment=concentration/(len(roi)/len(channels)),lateralization=float(np.mean(lateral)),
            left_hand_lateralization=lateral[0],right_hand_lateralization=lateral[1],**ig))
        deletion_result=deletion(view,rawtest,baseline,ytest,importance,seed+771)
        random_view=randomized_view(view,seed+8801)
        random_importance,random_ig=channel_ig(random_view,rawtest,baseline,ytest)
        random_deletion=deletion(random_view,rawtest,baseline,ytest,random_importance,seed+771)
        correlation=spearmanr(importance,random_importance).statistic
        faith.append(dict(arm=arm,kind='faithfulness',**deletion_result,
            randomization_spearman=float(correlation) if np.isfinite(correlation) else None,
            randomized_gap=random_deletion['faithfulness_gap'],randomized_curves=random_deletion['curves'],
            gap_collapse=deletion_result['faithfulness_gap']-random_deletion['faithfulness_gap'],
            randomized_ig_completeness_max_abs=random_ig['ig_completeness_max_abs']))
        if random_view.head is not None: random_view.head.close()
        del random_view
        for band,low,high in BANDS:
            for intervention in ('bandstop','phase_scramble'):
                raw=m.bandstop(rawtest,250,(low,high)) if intervention=='bandstop' else m.phase_scramble(rawtest,250,(low,high),seed+int(low)*101)
                z=view.predict(raw.astype(np.float32))
                accuracy=float(np.mean(z.argmax(1)==ytest)*100)
                neuro.append(dict(arm=arm,kind='spectral',band=band,intervention=intervention,
                    accuracy=accuracy,accuracy_drop_pp=base_accuracy-accuracy,
                    max_fft_magnitude_error=float(np.max(np.abs(np.abs(np.fft.rfft(raw,axis=-1))-np.abs(np.fft.rfft(rawtest.astype(float),axis=-1))))) if intervention=='phase_scramble' else None))
        for window in range(4):
            raw=occlude_window(rawtest,baseline,window)
            accuracy=float(np.mean(view.predict(raw).argmax(1)==ytest)*100)
            temporal.append(dict(arm=arm,kind='occlusion',window=window,accuracy=accuracy,accuracy_drop_pp=base_accuracy-accuracy))
        for shift in SHIFTS:
            # Round halves away from zero; +/-50ms at 250 Hz becomes +/-13 samples.
            samples=int(np.sign(shift)*np.floor(abs(shift)*.25+.5))
            accuracy=float(np.mean(view.predict(np.roll(rawtest,samples,axis=-1)).argmax(1)==ytest)*100)
            temporal.append(dict(arm=arm,kind='shift',shift_ms=shift,shift_samples=samples,
                actual_shift_ms=samples*4,accuracy=accuracy,accuracy_drop_pp=base_accuracy-accuracy,
                accuracy_retention=accuracy/base_accuracy if base_accuracy else None))
        json_write(stage_path,dict(identity=stage_identity,neurophysiology=neuro[stage_start[0]:],
            temporal=temporal[stage_start[1]:],faithfulness=faith[stage_start[2]:]))
    for arm in ('Student CE','Direct fc KD','Aux-FC Folded','WCC Main','WCC Folded'):
        neuro.append(dict(arm=arm,kind='haufe',**haufe(views[arm],rawcal)))
    for view in views.values():
        if view.head is not None:view.head.close()
    return dict(confidence=confidence,geometry=geometry,representation=representation,
        neurophysiology=neuro,temporal=temporal,faithfulness=faith,embeddings=embeddings,
        embedding_labels=ytest.tolist() if embeddings else [],
        analysis_seconds=time.monotonic()-started,teacher_ig_coverage='all 81 cell/subject/seed groups',
        baseline='pointwise mean waveform over subject calibration trials only',
        haufe_teacher='not applicable: no native sensor-spanning first spatial filter in CBraMod',
        source_manifest_sha256=source.source_manifest_sha256,train_uid_sha256=f.uid_hash(uids),
        test_uid_sha256=f.uid_hash(testuids),calibration_trials=len(ycal),test_trials=len(ytest))

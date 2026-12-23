"""Train-only physiology and linear heads for physio_head_kd_v1.

OOF partitions are persisted identities. Reusing them when perturbing a label
is essential: re-stratifying after the perturbation changes the experiment.
Every outer fold refits physiological bases, scales, factor heads, aggregation,
regularization and head-family selection without its held-out labels.
"""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_THREAD_LIMIT','NUMEXPR_MAX_THREADS'):
    os.environ[_key] = '1'

import numpy as np
import hashlib
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn import functional as F
from diagnostics import physio_projection_lib as lib
from diagnostics.wcc_step2_metrics import scores

VARIANTS = ('physio_only_riem','physio_only_fbcsp','physio_only_form1_ens',
    'frozen_fm_only_ridge','form1_proj_only','form1_proj_plus_res','form1_joint_ce_align',
    'form2_two_stage_bottleneck','form2_joint_bottleneck')
JOINT_LAMBDAS = (0.01, 0.1, 1.0)
_PHYS_CACHE = {}
_FACTOR_CACHE = {}


def clear_caches():
    _PHYS_CACHE.clear()
    _FACTOR_CACHE.clear()


def _key(primitive, y=None):
    h=hashlib.sha256()
    for name,value in sorted(primitive.items()):
        h.update(name.encode());h.update(np.ascontiguousarray(value).tobytes())
    if y is not None:h.update(np.asarray(y).tobytes())
    return h.digest()


def folds(y, seed):
    if np.bincount(y).min() < 5:
        raise ValueError('Strict stratified five-fold requires five samples per class')
    return [(a, b) for a,b in StratifiedKFold(5, shuffle=True, random_state=int(seed)).split(y,y)]


def validate_folds(splits, n):
    seen = np.zeros(n, dtype=int)
    if len(splits) != 5:
        raise ValueError('Exactly five folds required')
    for tr, va in splits:
        if (len(set(tr)&set(va)) or set(tr)|set(va) != set(range(n))):
            raise ValueError('OOF train/held-out overlap or missing sample')
        seen[va] += 1
    if not np.all(seen == 1):
        raise ValueError('OOF coverage must be exactly once')


def primitives(raw, dataset):
    """Trial-local operations only: safe to compute once before cross-fitting."""
    bands = [lib.bandpass_filter(raw, lo, hi) for _,lo,hi in lib.RIEM_BANDS]
    p = lib.compute_bandpower_6(raw)
    periodic, aper = lib.compute_periodic_and_aperiodic(raw)
    return dict(covs=np.stack([lib.compute_spd_covariances(x) for x in bands], axis=1),
        csp_covs=np.stack([lib.compute_spd_covariances(x, reg=1e-3) for x in bands],axis=1),
        # Unregularized covariance reproduces csp_logvar exactly, including demeaning.
        variance_covs=np.stack([lib.compute_spd_covariances(x, reg=0.) for x in bands],axis=1),
        timedyn=lib.compute_timedyn_features(raw,lib.BNCI001_CHANNELS,dataset=dataset)['feat'],
        nuisance=lib.compute_nuisance_features(raw,p,aper,lib.BNCI001_CHANNELS,dataset=dataset)['feat'],
        power=p,periodic=periodic)


def subset(primitive, rows):
    return {k:v[rows] for k,v in primitive.items()}


def compress(train, test, components):
    scaler = StandardScaler().fit(train)
    pca = PCA(n_components=min(components,len(train)-2,train.shape[1]),svd_solver='full')
    a = pca.fit_transform(scaler.transform(train))
    b = pca.transform(scaler.transform(test))
    # SVD sign is deterministic, but orient explicitly against physical loadings.
    signs = np.sign(pca.components_[np.arange(len(pca.components_)),np.abs(pca.components_).argmax(1)])
    return a*signs, b*signs


def physiology(train, y, test):
    """All spatial filters/means/PCA/scales fitted only to this call's train."""
    cache_key=(_key(train,y),_key(test))
    if cache_key in _PHYS_CACHE:return _PHYS_CACHE[cache_key]
    riem_a, riem_b, csp_a, csp_b = [], [], [], []
    full_riem_a,full_riem_b=[],[]
    classes = np.unique(y)
    for band in range(4):
        state = lib.fit_riemannian_ts(train['covs'][:,band])
        a = lib.transform_riemannian_ts(train['covs'][:,band],state)
        b = lib.transform_riemannian_ts(test['covs'][:,band],state)
        full_riem_a.append(a);full_riem_b.append(b)
        a,b = compress(a,b,16)
        riem_a.append(a); riem_b.append(b)
        for cls in ([classes[1]] if len(classes)==2 else classes):
            covs = train['csp_covs'][:,band]
            c0,c1 = covs[y!=cls].mean(0),covs[y==cls].mean(0)
            cc = c0+c1
            _,vectors = eigh(c0,(cc+cc.T)/2+1e-8*np.eye(cc.shape[0]))
            w = vectors[:,np.r_[0:2,cc.shape[0]-2:cc.shape[0]]].T
            def transform(cov):
                v = np.einsum('fc,ncd,fd->nf',w,cov,w)+1e-12
                return np.log(v/v.sum(1,keepdims=True))
            csp_a.append(transform(train['variance_covs'][:,band]))
            csp_b.append(transform(test['variance_covs'][:,band]))
    ca,cb = np.concatenate(csp_a,1),np.concatenate(csp_b,1)
    ta,tb = compress(train['timedyn'],test['timedyn'],8)
    na,nb = compress(train['nuisance'],test['nuisance'],8)
    full_a,full_b=np.concatenate(full_riem_a,1),np.concatenate(full_riem_b,1)
    joint_a,joint_b=compress(full_a,full_b,16)
    # Historical Stage A uses one PCA-16 over concatenated four-band TS.
    # The four independent PCA-16 spaces above are Form-1 factor classifiers.
    pa,pb = np.concatenate([joint_a,ca,ta],1),np.concatenate([joint_b,cb,tb],1)
    scaler = StandardScaler().fit(pa)
    ns = StandardScaler().fit(na)
    result=dict(riem_train=riem_a,riem_test=riem_b,csp_train=ca,csp_test=cb,
        time_train=ta,time_test=tb,phi_train=scaler.transform(pa),phi_test=scaler.transform(pb),
        nuisance_train=ns.transform(na),nuisance_test=ns.transform(nb),
        riem_full_train=full_a,riem_full_test=full_b,joint_riem_train=joint_a,joint_riem_test=joint_b)
    _PHYS_CACHE[cache_key]=result
    return result


def ridge(x, y, test):
    return lib.fast_exact_ridge_cv(x,y,test)


def linear_ridge(x, y, test):
    """Exact SVD-LOO Ridge plus exported primal weight/intercept (readout only)."""
    a,b,alphas = ridge(x,y,test)
    mean=x.mean(0); scale=np.where(x.std(0)<1e-12,1.,x.std(0))*np.sqrt(x.shape[1])
    xc=(x-mean)/scale
    u,s,vt=np.linalg.svd(xc,full_matrices=False)
    yc=y-y.mean(0)
    weights=(vt.T @ ((s[:,None]/(s[:,None]**2+alphas[None,:]))*(u.T@yc)))/scale[:,None]
    bias=y.mean(0)-mean@weights
    np.testing.assert_allclose(test@weights+bias,b,atol=1e-8,rtol=1e-8)
    return a,b,weights.T,bias,alphas


def factor_fit(p,y,k):
    onehot=np.eye(k)[y]
    train,test=[],[]
    for a,b in zip(p['riem_train'],p['riem_test']):
        za,zb,_=ridge(a,onehot,b);train.append(za);test.append(zb)
    lda=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(p['csp_train'],y)
    def lda_logits(x):
        z=lda.decision_function(x)
        return np.column_stack([-z/2,z/2]) if k==2 else z
    train.append(lda_logits(p['csp_train']));test.append(lda_logits(p['csp_test']))
    za,zb,_=ridge(p['time_train'],onehot,p['time_test']);train.append(za);test.append(zb)
    a,b=np.stack(train,-1),np.stack(test,-1)
    # Unit centered-class logit std, fitted on the available training rows only.
    scale=np.maximum((a-a.mean(1,keepdims=True)).std(axis=(0,1)),1e-6)
    return (a-a.mean(1,keepdims=True))/scale,(b-b.mean(1,keepdims=True))/scale


def factor_oof(primitive,y,k,splits):
    validate_folds(splits,len(y))
    cache_key=(_key(primitive,y),tuple(tuple(va) for _,va in splits))
    if cache_key in _FACTOR_CACHE:return _FACTOR_CACHE[cache_key]
    out=np.empty((len(y),k,6))
    for tr,va in splits:
        p=physiology(subset(primitive,tr),y[tr],subset(primitive,va))
        out[va]=factor_fit(p,y[tr],k)[1]
    _FACTOR_CACHE[cache_key]=out
    return out


def simplex(z,y):
    m=z.shape[-1]
    def objective(pi):
        logits=z@pi
        lp=logits-logsumexp(logits,axis=1,keepdims=True)
        prob=np.exp(lp);prob[np.arange(len(y)),y]-=1
        loss=-lp[np.arange(len(y)),y].mean()+.01*np.square(pi-1/m).sum()
        grad=np.einsum('nk,nkm->m',prob,z)/len(y)+.02*(pi-1/m)
        return loss,grad
    result=minimize(objective,np.ones(m)/m,jac=True,method='SLSQP',bounds=[(0,1)]*m,
        constraints=[dict(type='eq',fun=lambda v:v.sum()-1,jac=lambda v:np.ones_like(v))],
        options=dict(maxiter=100,ftol=1e-9))
    if not result.success: raise RuntimeError('Simplex fitting failed: '+result.message)
    pi=np.maximum(result.x,0);return pi/pi.sum()


def reduced_features(x,test):
    """Exact train-row span, retaining the same standardized 1/sqrt(D) geometry."""
    x=np.asarray(x,dtype=np.float64);test=np.asarray(test,dtype=np.float64)
    mean=x.mean(0);scale=np.where(x.std(0)<1e-12,1.,x.std(0))*np.sqrt(x.shape[1])
    xc=(x-mean)/scale;xt=(test-mean)/scale
    u,s,vt=np.linalg.svd(xc,full_matrices=False)
    mask=s>max(s[0]*1e-10,1e-12)
    return xc@vt[mask].T,xt@vt[mask].T


def joint_fit(x,y,alignment,test,form,wd,initial_phi=None,initial_readout=None):
    """Linear heads, deterministic full-batch L-BFGS; no neural feature fitting."""
    x,test=reduced_features(x,test)
    tx,tt=torch.from_numpy(x),torch.from_numpy(test)
    yy=torch.from_numpy(y);target=torch.from_numpy(alignment)
    k=int(y.max())+1
    width=alignment.shape[1]
    # Least-squares alignment initialization is deterministic and label-split local.
    design=np.c_[x,np.ones(len(x))]
    init=np.linalg.lstsq(np.r_[design,np.eye(design.shape[1])*.1],
        np.r_[alignment,np.zeros((design.shape[1],width))],rcond=None)[0]
    a=torch.nn.Parameter(torch.from_numpy(init[:-1].T.copy()))
    c=torch.nn.Parameter(torch.from_numpy(init[-1].copy()))
    parameters=[a,c]
    if form=='form2':
        v,b=initial_readout
        v=torch.nn.Parameter(torch.from_numpy(v.copy()));b=torch.nn.Parameter(torch.from_numpy(b.copy()))
        parameters += [v,b]
    opt=torch.optim.LBFGS(parameters,lr=1.,max_iter=60,tolerance_grad=1e-7,
                          tolerance_change=1e-10,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        rep=F.linear(tx,a,c)
        logits=rep.reshape(len(x),k,-1).mean(-1) if form=='form1' else F.linear(rep,v,b)
        # Frobenius regularization in original standardized feature coordinates.
        loss=F.cross_entropy(logits,yy)+F.mse_loss(rep,target)+wd*a.square().sum()
        if form=='form2':loss=loss+wd*v.square().sum()
        loss.backward();return loss
    opt.step(closure)
    with torch.no_grad():
        ra=F.linear(tx,a,c).numpy();rb=F.linear(tt,a,c).numpy()
        if form=='form1':
            return dict(rep_train=ra.reshape(len(x),k,6),rep_test=rb.reshape(len(test),k,6),
                        readout_weight=None,readout_bias=None)
        return dict(rep_train=ra,rep_test=rb,readout_weight=v.detach().numpy(),readout_bias=b.detach().numpy())


def head_fit(x,y,test,p,z_oof,seed,*,wd=.1,primitive=None,wd_form1=None,wd_form2=None):
    """One fit; z_oof was generated exclusively within this fit's training rows."""
    k=int(y.max())+1;onehot=np.eye(k)[y]
    z_ins,z_test=factor_fit(p,y,k)
    native_a,native_b,_=ridge(x,onehot,test)
    projection_a,projection_b,_=ridge(x,z_oof.reshape(len(x),-1),test)
    projection_a=projection_a.reshape(len(x),k,6);projection_b=projection_b.reshape(len(test),k,6)
    # Inner OOF predictions select pi and the Form-2 linear readout.
    inner=folds(y,seed)
    proj_oof=np.empty_like(projection_a);native_oof=np.empty_like(native_a)
    phi_oof=np.empty_like(p['phi_train'])
    for tr,va in inner:
        if primitive is None:
            raise ValueError('Trial-local primitives required for fully nested physiological cross-fitting')
        ip=physiology(subset(primitive,tr),y[tr],subset(primitive,va))
        iz=factor_oof(subset(primitive,tr),y[tr],k,folds(y[tr],seed+700))
        proj_oof[va]=ridge(x[tr],iz.reshape(len(tr),-1),x[va])[1].reshape(len(va),k,6)
        native_oof[va]=ridge(x[tr],onehot[tr],x[va])[1]
        phi_oof[va]=ridge(x[tr],ip['phi_train'],x[va])[1]
    # These are inner selection statistics only. Honest outer OOF below refits
    # the ENTIRE pipeline, including factor generation and these inner choices.
    pi=simplex(proj_oof,y)
    residual_scale=max(float((native_oof-native_oof.mean(1,keepdims=True)).std()),1e-6)
    res_oof=np.concatenate([proj_oof,(native_oof/residual_scale)[:,:,None]],-1)
    pir=simplex(res_oof,y)
    ra=np.concatenate([projection_a,(native_a/residual_scale)[:,:,None]],-1)
    rb=np.concatenate([projection_b,(native_b/residual_scale)[:,:,None]],-1)
    phi_a,phi_b,_=ridge(x,p['phi_train'],test)
    _,_,v,b,alphas=linear_ridge(phi_oof,onehot,phi_b)
    joint1=joint_fit(x,y,z_oof.reshape(len(x),-1),test,'form1',wd if wd_form1 is None else wd_form1)
    joint2=joint_fit(x,y,p['phi_train'],test,'form2',wd if wd_form2 is None else wd_form2,initial_readout=(v,b))
    pri=simplex(z_oof,y)
    riem_a,riem_b,_=ridge(p['riem_full_train'],onehot,p['riem_full_test'])
    def item(a,b,pi=None,**more):
        return dict(rep_train=a,rep_test=b,pi=pi,**more)
    return {
        'physio_only_riem':item(riem_a,riem_b),
        'physio_only_fbcsp':item(z_ins[:,:,4],z_test[:,:,4]),
        'physio_only_form1_ens':item(z_ins,z_test,pri),
        'frozen_fm_only_ridge':item(native_a,native_b),
        'form1_proj_only':item(projection_a,projection_b,pi),
        'form1_proj_plus_res':item(ra,rb,pir),
        'form1_joint_ce_align':dict(joint1,pi=np.ones(6)/6),
        'form2_two_stage_bottleneck':item(phi_a,phi_b,readout_weight=v,readout_bias=b),
        'form2_joint_bottleneck':dict(joint2,pi=None),
    }


def logits(item, which):
    r=item['rep_'+which]
    if item.get('readout_weight') is not None:
        return r@item['readout_weight'].T+item['readout_bias']
    return r@item['pi'] if r.ndim==3 else r


def select_variant(stats,form):
    default,joint=(('form1_proj_plus_res','form1_joint_ce_align') if form=='form1' else
                   ('form2_two_stage_bottleneck','form2_joint_bottleneck'))
    # Predeclared: >=.01 nats gain, and no accuracy loss; no outer-test inputs.
    return joint if (stats[joint]['nll'] < stats[default]['nll']-.01 and
                     stats[joint]['accuracy'] >= stats[default]['accuracy']) else default


def audit_heads(x,y,test,train_primitive,test_primitive,seed,splits=None):
    """Honest outer five-fold audit plus full-calibration fit and OOF targets.

    OOF Form-2 coordinates are fold-local PCA/CSP coordinates. Their physical
    blocks and PCA signs are fixed, but rotations may differ. Store fold-local
    readouts/logits; never apply the full-fit readout to generate OOF logits.
    This coordinate variation is an explicitly reported alternative explanation.
    """
    splits=folds(y,seed) if splits is None else splits
    validate_folds(splits,len(y))
    k=int(y.max())+1
    outer_logits={name:np.empty((len(y),k)) for name in VARIANTS}
    outer_reps={name:None for name in VARIANTS}
    selected_oof={'form1':[],'form2':[]}
    details=[]
    # A common wd is chosen using nested calibration-only validation below.
    # Joint optimization is repeated for the small fixed regularization grid.
    for fold,(tr,va) in enumerate(splits):
        tp,vp=subset(train_primitive,tr),subset(train_primitive,va)
        phys=physiology(tp,y[tr],vp)
        inner=folds(y[tr],seed+100+fold)
        z=factor_oof(tp,y[tr],k,inner)
        # Select regularization/family on a separate internal five-fold audit.
        # Its physiological bases are refitted, and factors for each fit are OOF.
        inner_predictions={wd:{name:np.empty((len(tr),k)) for name in
            ('form1_proj_plus_res','form1_joint_ce_align','form2_two_stage_bottleneck','form2_joint_bottleneck')}
            for wd in JOINT_LAMBDAS}
        for it,iv in inner:
            ip=physiology(subset(tp,it),y[tr][it],subset(tp,iv))
            iz=factor_oof(subset(tp,it),y[tr][it],k,folds(y[tr][it],seed+200+fold))
            for wd in JOINT_LAMBDAS:
                fit=head_fit(x[tr][it],y[tr][it],x[tr][iv],ip,iz,seed+300+fold,wd=wd,primitive=subset(tp,it))
                for name in inner_predictions[wd]:
                    inner_predictions[wd][name][iv]=logits(fit[name],'test')
        stats_by_wd={wd:{name:scores(z,y[tr]) for name,z in preds.items()}
                     for wd,preds in inner_predictions.items()}
        wd1=min(JOINT_LAMBDAS,key=lambda w:stats_by_wd[w]['form1_joint_ce_align']['nll'])
        wd2=min(JOINT_LAMBDAS,key=lambda w:stats_by_wd[w]['form2_joint_bottleneck']['nll'])
        fit=head_fit(x[tr],y[tr],x[va],phys,z,seed+400+fold,wd_form1=wd1,wd_form2=wd2,primitive=tp)
        for name,item in fit.items():
            outer_logits[name][va]=logits(item,'test')
            if outer_reps[name] is None:
                outer_reps[name]=np.empty((len(y),)+item['rep_test'].shape[1:])
            outer_reps[name][va]=item['rep_test']
        choices={'form1':select_variant(stats_by_wd[wd1],'form1'),
                 'form2':select_variant(stats_by_wd[wd2],'form2')}
        for form in choices:
            name=choices[form]
            selected_oof[form].append(dict(rows=va,variant=name,representation=fit[name]['rep_test'],
                logits=logits(fit[name],'test'),pi=fit[name]['pi'],
                readout_weight=fit[name].get('readout_weight'),readout_bias=fit[name].get('readout_bias')))
        details.append(dict(fold=fold,train=tr.tolist(),held_out=va.tolist(),wd=dict(form1=wd1,form2=wd2),
                            selection=choices,inner_stats=stats_by_wd))
    oof_stats={name:scores(z,y) for name,z in outer_logits.items()}
    full_phys=physiology(train_primitive,y,test_primitive)
    z_oof=factor_oof(train_primitive,y,k,splits)
    # Global family choice is used for full-fit/in-sample targets and test only.
    choices={form:select_variant(oof_stats,form) for form in ('form1','form2')}
    wd1=min(JOINT_LAMBDAS,key=lambda w:np.mean([d['inner_stats'][w]['form1_joint_ce_align']['nll'] for d in details]))
    wd2=min(JOINT_LAMBDAS,key=lambda w:np.mean([d['inner_stats'][w]['form2_joint_bottleneck']['nll'] for d in details]))
    full=head_fit(x,y,test,full_phys,z_oof,seed+500,wd_form1=wd1,wd_form2=wd2,primitive=train_primitive)
    return dict(full=full,oof_logits=outer_logits,oof_representations=outer_reps,
        oof_stats=oof_stats,selected_oof=selected_oof,choices=choices,folds=details,
        factor_oof=z_oof,phys=full_phys,full_regularization=dict(form1=wd1,form2=wd2))

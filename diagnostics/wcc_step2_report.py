"""Strict cohort export and static publication figures for WCC Step 2."""
from __future__ import annotations
from diagnostics import wcc_step2_metrics as m
import csv
import fcntl
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from experiments.storage import require_report_output, require_external_output

ARMS=('Student CE','Direct fc KD','Aux-FC Folded','WCC Folded','Teacher CE')
COLORS=dict(zip(ARMS,('#555555','#0072B2','#E69F00','#009E73','#CC79A7')))
FIGURES=('fig1_architecture_contrast_ifnet_vs_eegnet',
 'fig2_confidence_rescue_calibration_and_weights','fig3_representation_cka_and_tsne',
 'fig4_neurophysiology_topomap_and_spectral','fig5_temporal_shift_occlusion_and_faithfulness')
SECTIONS=('confidence','geometry','representation','neurophysiology','temporal','faithfulness')


def csv_write(path,rows):
    path=require_report_output(path);path.parent.mkdir(parents=True,exist_ok=True)
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def load_records():
    from diagnostics.wcc_nocam_folded_step2_mechanisms import CELLS,SEEDS,records_path,validated_record
    rows=[]
    for pair,ds in CELLS:
        for subject in range(9):
            for seed in SEEDS:
                if not validated_record(pair,ds,subject,seed):
                    raise ValueError(f'Final export requires complete cohort: {pair}/{ds}/s{subject}/{seed}')
                rows.append(json.loads(records_path(pair,ds,subject,seed).read_text()))
    return rows


def flattened(records,section):
    return [dict(pair=g['pair'],dataset=g['dataset'],subject=g['subject'],seed=g['seed'],**r)
            for g in records for r in g[section]]


def estimate(rows,key,**where):
    selected=[r for r in rows if all(r.get(k)==v for k,v in where.items())]
    by={(r['subject'],r['seed']):r.get(key) for r in selected}
    if len(by)!=len(selected):raise ValueError('Duplicate aggregation record: '+str(where))
    value=np.array([[by.get((s,z),np.nan) for z in (666,667,668)] for s in range(9)],dtype=float)
    valid=np.isfinite(value)
    if valid.all():return m.subject_summary(value)
    # Undefined conditional metrics retain their denominator and no full-cohort CI.
    per_seed=[float(value[:,i][valid[:,i]].mean()) if valid[:,i].any() else None for i in range(3)]
    return dict(mean=float(np.mean(per_seed)) if all(v is not None for v in per_seed) else None,n_valid=int(valid.sum()),
                valid_per_seed=valid.sum(0).tolist(),n_expected=27,ci95_low=None,ci95_high=None,optional_incomplete=True)


def avg(rows,key,**where):
    v=estimate(rows,key,**where)['mean']
    return np.nan if v is None else v


def save_figure(fig,root,name):
    result={}
    for ext in ('png','pdf'):
        path=require_report_output(root/(name+'.'+ext))
        fig.savefig(path,dpi=300,facecolor='white')
        if path.stat().st_size<1000:raise ValueError('Empty figure: '+str(path))
        result[ext]=dict(path=str(path),bytes=path.stat().st_size)
    with Image.open(root/(name+'.png')) as im:
        im.verify()
    with Image.open(root/(name+'.png')) as im:
        width,height=im.size
        if width<2400 or height<1800:raise ValueError('Insufficient figure pixel dimensions')
        dpi=list(im.info.get('dpi',()))
        if len(dpi)!=2 or any(abs(v-300)>1 for v in dpi):raise ValueError('Figure must be 300 DPI')
        result.update(width=width,height=height,dpi=dpi)
    if not (root/(name+'.pdf')).read_bytes().startswith(b'%PDF'):raise ValueError('Invalid PDF')
    plt.close(fig)
    return result


def line(ax,x,y,label,color=None):
    ax.plot(x,y,'o-',ms=3,lw=1.5,label=label,color=color)
    ax.spines[['top','right']].set_visible(False)


def figures(records,root,data):
    from diagnostics.wcc_nocam_folded_step2_mechanisms import CELLS,REPRESENTATIVES
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,
                         'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300})
    c,g,r,n,t,f=(data[s] for s in SECTIONS)
    cells=list(CELLS);titles=['IFNet · binary','IFNet · four-class','EEGNet · binary'];outputs={}
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for i,((pair,ds),title) in enumerate(zip(cells,titles)):
        ax=axes[0,i];xs=np.arange(len(ARMS))
        stats=[estimate(c,'accuracy',pair=pair,dataset=ds,arm=a,kind='scores',split='test') for a in ARMS]
        means=[v['mean'] for v in stats]
        ax.bar(xs,means,color=[COLORS[a] for a in ARMS])
        ax.errorbar(xs,means,yerr=np.array([[v['mean']-v['ci95_low'] for v in stats],
                    [v['ci95_high']-v['mean'] for v in stats]]),fmt='none',color='black',capsize=3)
        ax.set(xticks=xs,xticklabels=['CE','Direct','Aux','WCC','Teacher'],ylabel='Accuracy (%)',title=title)
        ax=axes[1,i]
        values=[avg(g,'cancellation_ratio',pair=pair,dataset=ds,arm=a,kind='features',split='test') for a in ('Student CE','WCC Folded')]
        ax.bar([0,1],values,color=[COLORS['Student CE'],COLORS['WCC Folded']]);ax.set_ylim(0,1.03)
        ax.set(xticks=[0,1],xticklabels=['Student CE','WCC'],ylabel='Temporal cancellation ratio')
        ax.text(.03,.08,'IFNet: log mean power → flatten → fc\nEEGNet: signed ELU features → flatten → fc\nWCC: mean feature → linear; folded into fc',transform=ax.transAxes,fontsize=8)
    fig.suptitle('Architecture contrast: native recipes; 9 subjects × 3 seeds; subject 95% CIs')
    outputs[FIGURES[0]]=save_figure(fig,root,FIGURES[0])

    fig,axes=plt.subplots(3,3,figsize=(14,11),layout='constrained')
    for i,((pair,ds),title) in enumerate(zip(cells,titles)):
        ax=axes[0,i]
        for arm in ('WCC Main','Aux-FC Main'):
            x=np.linspace(0,1,11)
            line(ax,x,[avg(c,'accuracy',pair=pair,dataset=ds,arm=arm,kind='alpha_curve',split='test',alpha=float(a)) for a in x],arm)
        ax.axvline(.5,color='grey',ls=':');ax.set(title=title,xlabel='Diagnostic α (no test selection)',ylabel='Accuracy (%)');ax.legend(fontsize=7)
        ax=axes[1,i];names=('main_only','aux_only')
        main=[avg(c,'main_margin',pair=pair,dataset=ds,arm='WCC Main',kind='quadrant',split='test',quadrant=q) for q in names]
        aux=[avg(c,'aux_margin',pair=pair,dataset=ds,arm='WCC Main',kind='quadrant',split='test',quadrant=q) for q in names]
        ax.bar(np.arange(2)-.17,main,.34,label='Main');ax.bar(np.arange(2)+.17,aux,.34,label='s_cam')
        ax.set(xticks=[0,1],xticklabels=['Main only correct','s_cam only correct'],ylabel='Top-two logit margin');ax.legend(fontsize=7)
        ax=axes[2,i]
        keys=('ece','nll','brier');x=np.arange(3)
        for j,a in enumerate(('Student CE','WCC Folded')):
            ax.bar(x+(j-.5)*.34,[avg(c,k,pair=pair,dataset=ds,arm=a,kind='scores',split='test') for k in keys],.34,label=a,color=COLORS[a])
        ax.set(xticks=x,xticklabels=['ECE','NLL','Brier'],ylabel='Unscaled metric');ax.legend(fontsize=7)
        dc=avg(g,'dc_fraction',pair=pair,dataset=ds,arm='WCC Folded',kind='weights',split='weights')
        cos=avg(g,'weight_cosine',pair=pair,dataset=ds,arm='WCC Folded',kind='weight_contrast',split='weights')
        ax.set_title(f'Folded DC energy={dc:.3f}; main/extra cosine={cos:.3f}',fontsize=9)
    fig.suptitle('Confidence and folding controls: scale fitted on calibration only; outer-test curves descriptive')
    outputs[FIGURES[1]]=save_figure(fig,root,FIGURES[1])

    fig=plt.figure(figsize=(14,14),layout='constrained');grid=fig.add_gridspec(4,3)
    for i,((pair,ds),title) in enumerate(zip(cells,titles)):
        ax=fig.add_subplot(grid[0,i]);matrix=np.array([[avg(r,k,pair=pair,dataset=ds,arm=a,kind='backbone') for k in ('cka_teacher','cka_ce')] for a in ARMS])
        im=ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis',aspect='auto');ax.set(yticks=range(5),yticklabels=ARMS,xticks=[0,1],xticklabels=['Teacher CE','Student CE'],title=title)
        for y in range(5):
            for x in range(2):ax.text(x,y,f'{matrix[y,x]:.2f}',ha='center',va='center',color='white' if matrix[y,x]<.6 else 'black')
        for j,s in enumerate(REPRESENTATIVES):
            group=next(v for v in records if (v['pair'],v['dataset'],v['subject'],v['seed'])==(pair,ds,s,666))
            xy=np.asarray(group['embeddings']['WCC Folded']);labels=np.asarray(group['embedding_labels'])
            ax=fig.add_subplot(grid[j+1,i]);ax.scatter(xy[:,0],xy[:,1],c=labels,cmap='tab10',s=10,alpha=.8,vmin=0,vmax=9)
            ax.set_title(f'{title} · WCC · s{s} · seed 666');ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('Linear CKA and fixed-seed t-SNE; separate embeddings have arbitrary coordinate systems')
    outputs[FIGURES[2]]=save_figure(fig,root,FIGURES[2])

    import mne
    inventory=json.loads((root/'inventory.json').read_text());channels=inventory['channels']
    montage=mne.channels.make_standard_montage('standard_1020')
    info=mne.create_info(channels,250,'eeg');info.set_montage(montage,match_case=False)
    csv_write(root/'montage.csv',[dict(channel=ch,x=info['chs'][i]['loc'][0],y=info['chs'][i]['loc'][1],z=info['chs'][i]['loc'][2]) for i,ch in enumerate(channels)])
    fig,axes=plt.subplots(5,3,figsize=(14,16),layout='constrained')
    for i,((pair,ds),title) in enumerate(zip(cells,titles)):
        for j,a in enumerate(('Student CE','WCC Folded')):
            vectors=[np.array(v['ig_absolute_channel_mean']) for v in n if v['pair']==pair and v['dataset']==ds and v['arm']==a and v['kind']=='spatial_ig']
            vector=np.mean([v/max(v.sum(),1e-12) for v in vectors],axis=0)
            image,_=mne.viz.plot_topomap(vector,info,axes=axes[j,i],show=False,cmap='viridis',contours=4)
            axes[j,i].set_title(f'{title} · {a}\nNormalized |IG|; calibration-mean baseline')
            fig.colorbar(image,ax=axes[j,i],shrink=.65)
        vectors=[np.array(v['haufe_sensor_rms']) for v in n if v['pair']==pair and v['dataset']==ds and v['arm']=='WCC Folded' and v['kind']=='haufe']
        vector=np.mean([v/max(v.sum(),1e-12) for v in vectors],axis=0)
        image,_=mne.viz.plot_topomap(vector,info,axes=axes[2,i],show=False,cmap='viridis',contours=4)
        axes[2,i].set_title(f'{title} · WCC Haufe forward-pattern RMS\nCalibration spatial-layer covariance')
        fig.colorbar(image,ax=axes[2,i],shrink=.65)
        for j,intervention in enumerate(('bandstop','phase_scramble')):
            ax=axes[3+j,i];bands=['delta_theta','mu','low_beta','high_beta','gamma']
            for a in ARMS:
                line(ax,np.arange(5),[avg(n,'accuracy_drop_pp',pair=pair,dataset=ds,arm=a,kind='spectral',intervention=intervention,band=b) for b in bands],a,COLORS[a])
            ax.set(xticks=range(5),xticklabels=['1–8','8–13','13–20','20–30','30–40'],ylabel='Accuracy drop (pp)',xlabel='Band (Hz)',title=intervention.replace('_',' '));ax.legend(fontsize=6,ncol=2)
    fig.suptitle('Verified 22-channel montage; scalp attribution and two spectral perturbations (descriptive)')
    outputs[FIGURES[3]]=save_figure(fig,root,FIGURES[3])

    fig,axes=plt.subplots(3,3,figsize=(14,11),layout='constrained')
    for i,((pair,ds),title) in enumerate(zip(cells,titles)):
        for a in ARMS:
            shifts=(-400,-200,-100,-50,0,50,100,200,400)
            line(axes[0,i],shifts,[avg(t,'accuracy_drop_pp',pair=pair,dataset=ds,arm=a,kind='shift',shift_ms=s) for s in shifts],a,COLORS[a])
            line(axes[1,i],range(4),[avg(t,'accuracy_drop_pp',pair=pair,dataset=ds,arm=a,kind='occlusion',window=w) for w in range(4)],a,COLORS[a])
        axes[0,i].set(title=title,xlabel='Circular shift (ms; ±50 rounded to ±52)',ylabel='Accuracy drop (pp)')
        axes[1,i].set(xticks=range(4),xticklabels=['0–1','1–2','2–3','3–4'],xlabel='Input occlusion window (s)',ylabel='Accuracy drop (pp)')
        axes[0,i].legend(fontsize=6,ncol=2)
        ax=axes[2,i];x=np.arange(5)
        ax.bar(x-.17,[avg(f,'faithfulness_gap',pair=pair,dataset=ds,arm=a,kind='faithfulness') for a in ARMS],.34,label='Trained')
        ax.bar(x+.17,[avg(f,'randomized_gap',pair=pair,dataset=ds,arm=a,kind='faithfulness') for a in ARMS],.34,label='Randomized')
        ax.set(xticks=x,xticklabels=['CE','Direct','Aux','WCC','Teacher'],ylabel='LeRF − MoRF accuracy AUC');ax.legend(fontsize=7)
    fig.suptitle('Input temporal sensitivity and channel-deletion faithfulness; no CAM localization claim')
    outputs[FIGURES[4]]=save_figure(fig,root,FIGURES[4])
    return outputs


def export():
    from diagnostics.wcc_nocam_folded_step2_mechanisms import REPORT,CELLS,json_write,sha
    records=load_records();root=require_report_output(REPORT/'summary.json').parent
    root.mkdir(parents=True,exist_ok=True)
    data={s:flattened(records,s) for s in SECTIONS}
    for s,rows in data.items():csv_write(root/(s+'.csv'),rows)
    parity=[];embeddings=[];curves=[];paired=[];seed_rows=[]
    for g in records:
        base={k:g[k] for k in ('pair','dataset','subject','seed')}
        for arm,v in g['parity'].items():
            for comparison in v['comparisons']:
                parity.append(dict(**base,arm=arm,reference=v['reference'],**comparison))
        for arm,xy in g['embeddings'].items():
            embeddings.extend(dict(**base,arm=arm,trial=i,label=g['embedding_labels'][i],x=p[0],y=p[1]) for i,p in enumerate(xy))
        for row in g['faithfulness']:
            for scope,key in [('trained','curves'),('randomized','randomized_curves')]:
                for curve in row[key]:
                    curves.extend(dict(**base,arm=row['arm'],scope=scope,order=curve['order'],deleted_channels=k,accuracy=a) for k,a in zip(curve['k'],curve['accuracy']))
    csv_write(root/'parity.csv',parity);csv_write(root/'tsne.csv',embeddings);csv_write(root/'deletion_curves.csv',curves)
    for pair,ds in CELLS:
        rows=[v for v in data['confidence'] if v['pair']==pair and v['dataset']==ds and v['kind']=='scores' and v['split']=='test']
        values={(v['arm'],v['subject'],v['seed']):v['accuracy'] for v in rows}
        for arm in ARMS:
            for seed in (666,667,668):
                seed_rows.append(dict(pair=pair,dataset=ds,arm=arm,seed=seed,
                    accuracy=float(np.mean([values[arm,s,seed] for s in range(9)]))))
            for subject in range(9):
                paired.append(dict(pair=pair,dataset=ds,arm=arm,subject=subject,
                    delta_vs_ce_pp=float(np.mean([values[arm,subject,z]-values['Student CE',subject,z] for z in (666,667,668)]))))
    csv_write(root/'seed_accuracy.csv',seed_rows);csv_write(root/'paired_subject_differences.csv',paired)
    figure_info=figures(records,root,data)
    summary=dict(status='complete',groups=81,student_arm_runs=324,verified_teacher_groups=81,
        prediction_head_comparisons=len(parity),differing_predictions=0,
        aggregation='equal subject means within each seed then equal seeds 666,667,668; paired subject t CI after seed averaging; exploratory, unadjusted',
        figures=figure_info,cells={},records=[dict(path=str(__import__('diagnostics.wcc_nocam_folded_step2_mechanisms',fromlist=['records_path']).records_path(g['pair'],g['dataset'],g['subject'],g['seed']))) for g in records])
    summary['compute_cost']=dict(analysis_wall_seconds_sum=sum(g['analysis_seconds'] for g in records),
        replay_wall_seconds_sum=sum(v['wall_seconds'] for g in records for v in g['parity'].values()),
        note='sum of per-worker wall times, not total elapsed or energy; concurrent workers overlap')
    summary['executed_code_sha256']={name:sha(Path(__file__).with_name(name)) for name in
        ('wcc_step2_report.py','wcc_step2_analysis.py','wcc_step2_metrics.py','wcc_nocam_folded_step2_mechanisms.py')}
    text=['# WCC no_cam Folded — Step 2 checkpoint interpretability','',
        'All 81 cell/subject/seed groups (324 student-arm replays plus verified Teacher CE) passed exact retained-prediction parity. '+str(len(parity))+' retained-head comparisons; **0 differing predictions**. Native folding requires raw logit error <1e-4, unchanged argmax, and zero extra parameters/FLOPs/hooks.','',
        'Accuracy (%) averages subjects equally within each seed, then seeds 666/667/668 equally. Paired 95% t intervals average seed deltas within each of nine subjects first. All test analyses are descriptive and unadjusted; no test-based tuning or causal transfer claim.','',
        '| Cell | CE | Direct | Aux Folded | WCC Folded | Teacher | WCC − CE [95% CI], pp |',
        '|---|---:|---:|---:|---:|---:|---|']
    for pair,ds in CELLS:
        where=dict(pair=pair,dataset=ds);c=data['confidence'];g=data['geometry'];n=data['neurophysiology'];f=data['faithfulness']
        acc={a:estimate(c,'accuracy',**where,arm=a,kind='scores',split='test') for a in ARMS}
        ce=acc['Student CE'];wcc=acc['WCC Folded'];d=m.subject_summary(np.array(wcc['subject_means'])[:,None].repeat(3,1)-np.array(ce['subject_means'])[:,None].repeat(3,1))
        key=pair+'/'+ds
        summary['cells'][key]=dict(accuracy=acc,wcc_minus_ce=d,
            confidence={a:{k:estimate(c,k,**where,arm=a,kind='scores',split='test') for k in ('ece','nll','brier','margin','entropy','logit_l2')} for a in ARMS},
            wcc_scale_matched=estimate(c,'accuracy',**where,arm='WCC Main',kind='scale_matched',split='test'),
            cancellation={a:estimate(g,'cancellation_ratio',**where,arm=a,kind='features',split='test') for a in ('Student CE','WCC Folded','Teacher CE')},
            weights={k:estimate(g,k,**where,arm='WCC Folded',kind='weights',split='weights') for k in ('dc_fraction','ac_fraction')},
            faithfulness={a:{k:estimate(f,k,**where,arm=a,kind='faithfulness') for k in ('morf_auc','lerf_auc','random_auc','faithfulness_gap','randomization_spearman','gap_collapse')} for a in ARMS})
        text.append('| '+key+' | '+' | '.join(f'{acc[a]["mean"]:.2f}' for a in ARMS)+f' | {d["mean"]:+.2f} [{d["ci95_low"]:+.2f}, {d["ci95_high"]:+.2f}] |')
    text+=['','## Confidence, feature geometry and faithfulness','']
    for key,v in summary['cells'].items():
        text.append(f'- **{key}**: WCC calibration-scale-matched diagnostic accuracy {v["wcc_scale_matched"]["mean"]:.2f}%; CE/WCC cancellation {v["cancellation"]["Student CE"]["mean"]:.3f}/{v["cancellation"]["WCC Folded"]["mean"]:.3f}; folded DC energy fraction {v["weights"]["dc_fraction"]["mean"]:.3f}; WCC LeRF−MoRF AUC {v["faithfulness"]["WCC Folded"]["faithfulness_gap"]["mean"]:.2f}; trained-minus-randomized gap {v["faithfulness"]["WCC Folded"]["gap_collapse"]["mean"]:.2f}.')
    text+=['','## Representation and calibration probe controls','']
    for pair,ds in CELLS:
        text+=['','| Cell / backbone | CKA to Teacher CE | CKA to Student CE | Silhouette | Davies–Bouldin | Fisher |',
               '|---|---:|---:|---:|---:|---:|']
        for arm in ARMS:
            vals=[avg(data['representation'],k,pair=pair,dataset=ds,arm=arm,kind='backbone') for k in ('cka_teacher','cka_ce','silhouette','davies_bouldin','fisher_ratio')]
            text.append('| '+pair+'/'+ds+' / '+arm+' | '+' | '.join(f'{v:.3f}' for v in vals)+' |')
        for arm in ('Student CE','Direct fc KD','Aux-FC Main','WCC Main'):
            vals=[avg(data['geometry'],'probe_accuracy',pair=pair,dataset=ds,arm=arm,kind='linear_probe',split='test',probe=mode) for mode in ('mean_time','flatten')]
            text.append(f'\n{pair}/{ds} {arm}: calibration-fitted pooled/flattened probe accuracy {vals[0]:.2f}/{vals[1]:.2f}%.')
    text+=['','## Neurophysiology and temporal stress tests','']
    for pair,ds in CELLS:
        text+=['','| Cell / arm | Sensorimotor ROI fraction | C3/C4 hand contralateral LI | LeRF−MoRF AUC | Randomization IG ρ |',
               '|---|---:|---:|---:|---:|']
        for arm in ARMS:
            roi=avg(data['neurophysiology'],'roi_concentration',pair=pair,dataset=ds,arm=arm,kind='spatial_ig')
            li=avg(data['neurophysiology'],'lateralization',pair=pair,dataset=ds,arm=arm,kind='spatial_ig')
            gap=avg(data['faithfulness'],'faithfulness_gap',pair=pair,dataset=ds,arm=arm,kind='faithfulness')
            rho=avg(data['faithfulness'],'randomization_spearman',pair=pair,dataset=ds,arm=arm,kind='faithfulness')
            text.append(f'| {pair}/{ds} / {arm} | {roi:.3f} | {li:+.3f} | {gap:.2f} | {rho:.3f} |')
        for intervention in ('bandstop','phase_scramble'):
            vals=[avg(data['neurophysiology'],'accuracy_drop_pp',pair=pair,dataset=ds,arm='WCC Folded',kind='spectral',intervention=intervention,band=b) for b in ('delta_theta','mu','low_beta','high_beta','gamma')]
            text.append(f'\n{pair}/{ds} WCC {intervention} drops (pp, bands 1–8 / 8–13 / 13–20 / 20–30 / 30–40 Hz): '+', '.join(f'{v:+.2f}' for v in vals)+'.')
        vals=[avg(data['temporal'],'accuracy_drop_pp',pair=pair,dataset=ds,arm='WCC Folded',kind='occlusion',window=w) for w in range(4)]
        shifts=[avg(data['temporal'],'accuracy_drop_pp',pair=pair,dataset=ds,arm='WCC Folded',kind='shift',shift_ms=w) for w in (-400,400)]
        text.append(f'\n{pair}/{ds} WCC input 1s-occlusion drops (pp): '+', '.join(f'{v:+.2f}' for v in vals)+f'; −400/+400ms circular-shift drops {shifts[0]:+.2f}/{shifts[1]:+.2f} pp.')
    text+=['','## Methods, provenance and limits','',
        '- Fixed diagnostic plan: calibration global-logit standard-deviation scale; α=0.0…1.0 by 0.1, no selection on test. Ten equal-width ECE bins; NLL and multiclass Brier in natural units. All four correctness quadrants retain counts and undefined values.',
        '- Temporal cancellation is ||mean_t F|| / mean_t ||F||. Pooled and flattened ridge probes have fixed α=1, standardization fit on calibration only, and explicit parameter counts; capacity differs. DC/AC decomposition and cosine concern actual effective classifier weights. Native recipe/architecture contrasts are observational.',
        '- Linear CKA uses aligned test trials and centered linear Gram matrices. Silhouette, Davies–Bouldin and Fisher ratios describe penultimate features. Fixed-seed t-SNE covers s6/s0/s4, seed666, all three cells; coordinate systems are separate and do not establish alignment.',
        '- IG uses 20 trapezoidal intervals (21 evaluations), fixed unperturbed predicted-class logits, the pointwise subject calibration-mean waveform baseline, and the exact native preprocessing forward with its linear adjoint. Completeness residuals are retained. No raw-zero baseline is substituted. Sensorimotor ROI: C3,C1,Cz,C2,C4,CP3,CP1,CPz,CP2,CP4. Contralateral LI uses C4 for left hand, C3 for right hand; four-class hand subset is descriptive.',
        '- Haufe A=Σx Wᵀ pinv(Σy) uses calibration activations at each first native student spatial filter, not discriminative weights as scalp maps. Signed full patterns and normalized sensor RMS are exported. CBraMod has no comparable sensor-spanning first spatial filter; its Haufe control is explicitly inapplicable. The exact source montage/class map and standard-1020 coordinates are retained in inventory.json/montage.csv.',
        '- Five bands: 1–8, 8–13, 13–20, 20–30, 30–40 Hz. Fourth-order Butterworth SOS forward/backward band-stop and independent in-band rFFT phase replacement provide two different interventions. Phase scrambling preserves magnitudes; band-stop need not. Raw perturbations pass through native preprocessing, including IFNet’s filter bank; sensitivity can reflect that preprocessing.',
        '- Temporal tests replace each 1s raw-input window with the calibration-mean waveform and use circular shifts −400…+400 ms; ±50 ms rounds to ±13 samples (±52 ms). Input sensitivity does not validate CAM temporal localization.',
        '- Faithfulness orders 22 channels by cohort mean absolute predicted-logit IG, with MoRF/LeRF/fixed-seed Random deletion at 0,2,…,22 channels and calibration-mean replacement. AUC integrates accuracy (%) over deletion fraction 0…1. Importance aggregation uses no test labels; test outcomes remain descriptive. Randomization resets final readout plus terminal student temporal convolutions (teacher: backbone Conv/Linear weights); BN statistics remain fixed. Correlation/gap collapse are sanity diagnostics, not guaranteed to pass.',
        '- No mechanism is retained solely from a positive post-hoc plot. Confidence-scale, feature polarity, representation, spatial grounding and perturbation results are convergent descriptive checks. Calibration probe gains can be single-model capacity effects; beyond-teacher errors do not prove transferred knowledge. Strong mechanism/causal conclusions remain inconclusive without predeclared discriminating training controls.',
        '- Historical predictions and production jobs were read-only. Checkpoint replays preserve native initialization, independent CUDA positions, split identities and 100-epoch budgets. Teacher epoch targets are cached under the external cache tree with identity and ordered-row validation; all temporary model states and resumable analysis records remain external. Two GPU workers maximum, shared cap 10, utilization-first/8-GiB policy, ≥10s polling, nice10, one CPU/inter-op thread and zero loader workers.',
        '', '## Files','', 'Five verified 300-DPI PNG/PDF pairs; six module CSVs, parity.csv, tsne.csv, deletion_curves.csv, paired_subject_differences.csv, seed_accuracy.csv, montage.csv, inventory.json, summary.json and this report. Per-run records and provenance remain in the external diagnostics tree. Generated reports are unstaged.']
    report=require_report_output(root/'report.md');report.write_text('\n'.join(text)+'\n')
    summary['report_sha256']=sha(report)
    json_write(root/'summary.json',summary,report=True)
    summary['retention']=prune_replay_checkpoints(records,summary)
    json_write(root/'summary.json',summary,report=True)
    return summary


def prune_replay_checkpoints(records,summary):
    """Delete only suite-created transient states after strict final export.

    Readers validate sealed records and source predictions without requiring
    removed checkpoints. Representative states remain independently loadable.
    """
    from diagnostics.wcc_nocam_folded_step2_mechanisms import (ARTIFACT,REPRESENTATIVES,
        DATA_CACHE_ROOT,group_key,json_write,sha,save_tensor,torch,validated_record)
    if summary.get('status')!='complete' or len(records)!=81 or summary.get('differing_predictions')!=0:
        raise ValueError('Pruning requires complete exact cohort and verified reports')
    for g in records:
        if not validated_record(g['pair'],g['dataset'],g['subject'],g['seed']):
            raise ValueError('Pruning requires sealed analysis records')
    for name in FIGURES:
        row=summary['figures'][name]
        if row['width']<2400 or row['height']<1800:raise ValueError('Unverified figure dimensions')
        for ext in ('png','pdf'):
            path=Path(row[ext]['path'])
            if not path.is_file() or path.stat().st_size!=row[ext]['bytes']:
                raise ValueError('Unverified figure before pruning')
    manifest=ARTIFACT/'retention.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        for row in saved['retained']:
            if sha(row['path'])!=row['sha256']:raise ValueError('Representative state changed')
        return saved
    handles=[];retained=[];deleted=[]
    try:
        # No process is signalled. Locks refuse deletion if a suite worker or
        # target-cache writer is still using a dependent state.
        for g in records:
            lock=(ARTIFACT/'reproductions'/group_key(g['pair'],g['dataset'],g['subject'],g['seed'])/'worker.lock').open('a')
            handles.append(lock);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cache=DATA_CACHE_ROOT/'diagnostics/wcc_nocam_folded_step2_v1/teacher_replay'
        for path in cache.glob('*/s*/run.lock'):
            lock=path.open('a');handles.append(lock);fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=ARTIFACT/'retention_plan.json'
        if plan.exists():
            value=json.loads(plan.read_text())
            for row in value['retained']:
                if sha(row['path'])!=row['sha256']:raise ValueError('Retention resume: representative changed')
            for row in value['deleted']:
                path=Path(row['path']);resolved=path.resolve()
                if not (resolved.is_relative_to(ARTIFACT.resolve()) or resolved.is_relative_to(cache.resolve())):
                    raise ValueError('Retention resume: path outside suite roots')
                path.unlink(missing_ok=True)
            json_write(manifest,value)
            return value
        rep=ARTIFACT/'representative_checkpoints'
        teachers={}
        for g in records:
            if g['subject'] not in REPRESENTATIVES or g['seed']!=666:continue
            key=(g['dataset'],g['subject'],g['seed'])
            teacher_target=rep/'teacher_ce'/g['dataset']/f's{g["subject"]}_seed666.pt'
            if key not in teachers:
                source=ARTIFACT/'teacher_terminals'/g['dataset']/f's{g["subject"]}_seed666.pt'
                state=torch.load(source,map_location='cpu',weights_only=False)
                save_tensor(teacher_target,dict(teacher=state['teacher'],probe=state.get('probe'),
                    dataset=g['dataset'],subject=g['subject'],seed=666,original_terminal_sha256=sha(source)))
                teachers[key]=teacher_target
                retained.append(dict(path=str(teacher_target),sha256=sha(teacher_target),kind='Teacher CE'))
            for arm in g['parity']:
                source=ARTIFACT/'reproductions'/group_key(g['pair'],g['dataset'],g['subject'],666)/arm/'model.pt'
                state=torch.load(source,map_location='cpu',weights_only=False)
                state['teacher_terminal']=str(teacher_target)
                target=rep/g['pair']/g['dataset']/f's{g["subject"]}_seed666'/(arm+'.pt')
                save_tensor(target,state)
                retained.append(dict(path=str(target),sha256=sha(target),original_checkpoint_sha256=g['parity'][arm]['checkpoint_sha256'],kind=arm))
        # Predeclare the full allowlist before deleting anything.
        candidates=list((ARTIFACT/'reproductions').glob('**/*.pt'))+list((ARTIFACT/'teacher_terminals').glob('**/*.pt'))+list(cache.glob('**/epoch*.pt'))
        for path in candidates:
            resolved=path.resolve()
            if not (resolved.is_relative_to(ARTIFACT.resolve()) or resolved.is_relative_to(cache.resolve())):
                raise ValueError('Refusing deletion outside suite-owned roots')
        for path in candidates:
            deleted.append(dict(path=str(path),bytes=path.stat().st_size))
        value=dict(status='complete',retained=retained,deleted_files=len(deleted),deleted_bytes=sum(v['bytes'] for v in deleted),
            dependency_check='all 81 sealed result readers pass without checkpoint requirement; all suite worker and teacher-target writer locks exclusively held; no unrelated files/processes changed',
            deleted=deleted)
        json_write(plan,value)
        for path in candidates:path.unlink()
        json_write(manifest,value)
        return value
    finally:
        for lock in handles:lock.close()

"""Independent retained-result checks and supplemental physiological diagnostics.

This reader never fits a teacher/student or changes experiment selections.
It measures class-template collapse as well as softmax saturation: Ridge can
memorize one-hot label templates without producing probabilities near one.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_THREAD_LIMIT','NUMEXPR_MAX_THREADS'):
    os.environ[_key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'

import argparse
import csv
from fractions import Fraction
import json
import math
import numpy as np
from scipy.special import logsumexp
from scipy.stats import t
from experiments.bidir import physio_head_kd_protocol as p
from experiments.bidir import fixed_fewshot as f
from experiments.storage import require_report_output
import torch


def collapse_statistics(scores,labels):
    """Class-centered scores distinguish memorized templates from variable physiology."""
    z=np.asarray(scores,dtype=np.float64);y=np.asarray(labels)
    if z.ndim!=2 or len(y)!=len(z) or not len(y) or not np.isfinite(z).all():
        raise ValueError('Finite, aligned scores and labels required')
    z=z-z.mean(1,keepdims=True)
    total=np.mean(np.square(z-z.mean(0)))
    residual=z.copy()
    for cls in np.unique(y):residual[y==cls]-=z[y==cls].mean(0)
    fraction=float(np.mean(np.square(residual))/total) if total>1e-20 else None
    logprob=z-logsumexp(z,axis=1,keepdims=True);prob=np.exp(logprob)
    return dict(within_class_score_variance_fraction=fraction,
        class_template_r2=None if fraction is None else 1-fraction,
        class_template_collapse=bool(fraction is not None and fraction<1e-4),
        degenerate_constant_scores=bool(total<=1e-20),
        probability_saturation_fraction=float((prob.max(1)>.999).mean()),
        entropy=float(-(prob*logprob).sum(1).mean()),
        accuracy=float((z.argmax(1)==y).mean()*100))


def fold_coverage(details,n):
    if len(details)!=5:raise ValueError('Exactly five outer folds required')
    seen=np.zeros(n,dtype=int)
    all_rows=set(range(n))
    for item in details:
        a,b=item['train'],item['held_out']
        if len(set(a))!=len(a) or len(set(b))!=len(b) or set(a)&set(b) or set(a)|set(b)!=all_rows:
            raise ValueError('Outer fold overlap, duplicates or incomplete coverage')
        seen[b]+=1
    if not np.all(seen==1):raise ValueError('Each calibration trial must be held out exactly once')


def scores_from_item(item,scope):
    rep=item['rep_'+scope]
    if item.get('readout_weight') is not None:return rep@item['readout_weight'].T+item['readout_bias']
    return rep@item['pi'] if rep.ndim==3 else rep


def family_choice(stats,form):
    simple,joint=(('form1_proj_plus_res','form1_joint_ce_align') if form=='form1' else
                  ('form2_two_stage_bottleneck','form2_joint_bottleneck'))
    return joint if stats[joint]['nll']<stats[simple]['nll']-.01 and stats[joint]['accuracy']>=stats[simple]['accuracy'] else simple


def exact_paired_counts(a,b):
    expected={(s,z) for s in range(9) for z in p.SEEDS}
    def index(rows):
        result={(r['subject'],r['seed']):r for r in rows}
        if len(result)!=len(rows):raise ValueError('Duplicate subject/seed count record')
        return result
    aa,bb=index(a),index(b)
    if set(aa)!=expected or set(bb)!=expected:return None
    delta=[]
    for subject in range(9):
        values=[]
        for seed in p.SEEDS:
            x,y=aa[subject,seed],bb[subject,seed]
            if any(not 0<=r['correct']<=r['total'] or r['total']<=0 for r in (x,y)):
                raise ValueError('Invalid retained correct/total count')
            values.append(100*(Fraction(x['correct'],x['total'])-Fraction(y['correct'],y['total'])))
        delta.append(sum(values)/3)
    mean=sum(delta)/9
    variance=sum((d-mean)**2 for d in delta)/8
    center=float(mean);half=float(t.ppf(.975,8))*math.sqrt(float(variance)/9)
    return dict(delta=center,ci95_low=center-half,ci95_high=center+half,
        wins=sum(d>0 for d in delta),ties=sum(d==0 for d in delta),losses=sum(d<0 for d in delta),
        subjects=9,seeds=list(p.SEEDS),subject_deltas=[float(d) for d in delta],df=8)


def correct_paired_report():
    """Exact integer-count arithmetic avoids spurious W/L for 1e-15 ties."""
    path=require_report_output(p.REPORT/'summary.json');summary=p.read(path)
    if not summary['complete']:raise ValueError('Final precision pass requires complete report')
    lookup={(c['pair'],c['dataset']):c for c in summary['cells']};denominators={}
    def counts(rows):
        result=[]
        for row in rows:
            source=row['source'];source=source['path'] if isinstance(source,dict) else source
            if source not in denominators:
                from pathlib import Path
                with np.load(Path(source).with_name('predictions.npz'),allow_pickle=False) as z:
                    denominators[source]=len(z['y'])
            n=denominators[source];correct=round(row['accuracy']*n/100)
            if abs(100*correct/n-row['accuracy'])>1e-10:raise ValueError('Accuracy is not supported by retained trial count')
            result.append(dict(subject=row['subject'],seed=row['seed'],correct=correct,total=n))
        return result
    for comparison in summary['paired_deltas']:
        cell=lookup[comparison['pair'],comparison['dataset']]
        a=cell['rows'][comparison['arm']]
        name=comparison['reference'];b=cell['rows'][name] if name in cell['rows'] else cell['historical'][name]
        value=exact_paired_counts(counts(a),counts(b))
        if value is None:raise ValueError('Incomplete paired comparison in final report')
        comparison.update(value,complete=True)
    for cell in summary['cells']:
        for arm in ('form1_oof_folded','form2_oof_folded'):
            primary=[r for r in summary['paired_deltas'] if (r['pair'],r['dataset'],r['arm'])==
                (cell['pair'],cell['dataset'],arm) and r['reference'] in p.ARMS[:3]]
            if len(primary)!=3:raise ValueError('Missing primary falsification contrast')
            cell['decisions'][arm]=('retain_supported' if all(r['ci95_low']>0 for r in primary) else
                'remove_supported' if any(r['ci95_high']<0 for r in primary) else 'inconclusive')
    precision='Equal seed means of retained integer correct/total counts; exact rational subject differences and sample variance before the two-sided t95 CI. W/T/L uses exact signs, with no floating-point pseudo-wins for true ties.'
    summary['paired_statistics_precision']=precision
    f.write_json(path,summary)
    csvpath=require_report_output(p.REPORT/'stepB_paired_deltas.csv')
    with csvpath.open(newline='') as stream:fields=next(csv.reader(stream))
    temporary=csvpath.with_name(csvpath.name+'.tmp')
    with temporary.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in summary['paired_deltas']:
            writer.writerow({k:json.dumps(row.get(k)) if isinstance(row.get(k),(list,dict)) else row.get(k) for k in fields})
    temporary.replace(csvpath)
    report=require_report_output(p.REPORT/'report.md');text=report.read_text()
    start='## Paired comparisons: OOF versus in-sample, Form 1 versus Form 2, and falsification controls'
    end='\n## Parity and folding gates'
    left,remaining=text.split(start,1);_,right=remaining.split(end,1)
    table=[start,'',precision,'','| Dataset / pair | Arm minus reference | Delta pp | t95 CI | W/T/L |','|---|---|---:|---|---|']
    for row in summary['paired_deltas']:
        table.append(f'| {row["dataset"]} / {row["pair"]} | {row["arm"]} − {row["reference"]} | {row["delta"]:.2f} | [{row["ci95_low"]:.2f}, {row["ci95_high"]:.2f}] | {row["wins"]}/{row["ties"]}/{row["losses"]} |')
    text=left+'\n'.join(table)+'\n'+end+right
    lines=text.splitlines()
    for cell in summary['cells']:
        prefix=f'- {cell["dataset"]} / {cell["pair"]}: '
        lines=[prefix+json.dumps(cell['decisions']) if line.startswith(prefix) else line for line in lines]
    report.write_text('\n'.join(lines)+'\n')
    return len(summary['paired_deltas'])


def supplemental_report(result,records):
    lines=['# Independent physiological-head verification','',
        'Calibration diagnostics below never enter head selection or student optimization. Accuracy is percent; variance fractions and saturation fractions are 0–1; entropy is in nats.',
        '', '## Class-template collapse and probability saturation','',
        '| Dataset | Teacher | Head | Scope | n/27 | Acc % | Within-class variance fraction | Template collapse fraction | Saturation fraction | Entropy |',
        '|---|---|---|---|---:|---:|---:|---:|---:|---:|']
    from diagnostics.physio_head_kd_lib import VARIANTS
    for ds in p.DATASETS:
        for teacher in p.TEACHERS:
            for variant in VARIANTS:
                for scope in ('insample','oof'):
                    rows=[r for r in records if (r['dataset'],r['teacher'],r['variant'],r['scope'])==(ds,teacher,variant,scope)]
                    expected={(s,z) for s in range(9) for z in p.SEEDS}
                    if len(rows)!=len({(r['subject'],r['seed']) for r in rows}):raise ValueError('Duplicate collapse record')
                    complete={(r['subject'],r['seed']) for r in rows}==expected
                    values=[]
                    for key in ('accuracy','within_class_score_variance_fraction','class_template_collapse',
                                'probability_saturation_fraction','entropy'):
                        value=float(np.mean([r[key] for r in rows])) if complete and all(r[key] is not None for r in rows) else None
                        values.append('' if value is None else f'{value:.4f}')
                    lines.append('| '+' | '.join([ds,teacher,variant,scope,str(len(rows))]+values)+' |')
    lines+=['',result['collapse_definition'],'',
        'The score-variance diagnostic is invariant to per-trial class-independent offsets. Ridge may fit one-hot label templates while its softmax remains unsaturated; these two checks must not be conflated.',
        '', '## Train-only family selection','',
        '| Dataset | Teacher | Form | n/27 | Joint selections | Nested/full family disagreements |',
        '|---|---|---|---:|---:|---:|']
    for ds in p.DATASETS:
        for teacher in p.TEACHERS:
            for form in ('form1','form2'):
                rows=[r for r in result['selection_records'] if (r['dataset'],r['teacher'],r['form'])==(ds,teacher,form)]
                joint='form1_joint_ce_align' if form=='form1' else 'form2_joint_bottleneck'
                nj=sum(r['selected']==joint for r in rows)
                differing=sum(v!=r['selected'] for r in rows for v in r['nested_selected'])
                lines.append(f'| {ds} | {teacher} | {form} | {len(rows)} | {nj} | {differing}/{len(rows)*5} |')
    lines+=['','Per-run default/joint OOF NLL, accuracy, choices and the predeclared rule are in verification.json. No test score is an input.',
        '', '## Allocated auxiliary training parameters','',
        '| Dataset | Pair | Arm | n/27 | Native parameters | Auxiliary training parameters | Classifier input dimension | Extra inference parameters |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for pair,ds in p.CASES:
        for arm in p.ARMS[1:]:
            rows=[r for r in result['training_parameter_counts'] if (r['pair'],r['dataset'],r['arm'])==(pair,ds,arm)]
            numbers=[]
            for key in ('native_parameters','auxiliary_trainable_parameters','classifier_input_dimension','additional_inference_parameters'):
                values={r[key] for r in rows}
                if len(values)>1:raise ValueError('Unexpected architecture variation across runs')
                numbers.append(str(next(iter(values))) if len(rows)==27 else '')
            lines.append('| '+' | '.join([ds,pair,arm,str(len(rows))]+numbers)+' |')
    lines+=['','Counts describe allocated trainable tensors. Simplex-zero columns may be inactive. Form-2 teacher readout weights are frozen buffers. Native counts are independently reconstructed from the verified architecture and checked against every retained runtime count.',
        '', '## Interpretation limits','',
        '- Form 2 has a feature bottleneck loss and a different representation from the requested no-FM Form-1 control. A gain against that control supports performance in this seven-arm comparison, but a claim that Form 2 requires the FM also needs a feature/loss-matched no-FM Form-2 control.',
        '- Fold-local PCA/CSP coordinates and nested teacher-family choices can differ from the full fit. The OOF/in-sample result compares honestly selected pipelines and cannot isolate sampling alone.',
        '- A positive auxiliary-supervision result does not by itself establish useful large/small-model interaction. Calibration, target confidence, loss geometry, trainable head size, dropout and clipping remain alternatives to a mechanistic claim.',
        '- MIRepNet/CBraMod have random-init controls in this request; NeuroGPT does not. Its own pretraining value is not isolated from its architecture by this study.',
        '- Historical arms have matched data and ordered splits, verified independently, but use different teacher/optimization recipes. They are performance references.',
        '',f'Verification complete={result["complete"]}; teachers checked={result["teachers_checked"]}/270; KD arms checked={result["arms_checked"]}/972.', '']
    path=require_report_output(p.REPORT/'verification.md');path.write_text('\n'.join(lines))
    if result['complete']:
        main=require_report_output(p.REPORT/'report.md')
        marker='\n## Independent verification and interpretation limits\n'
        text=main.read_text().split(marker)[0]
        text+=marker+'\nAll 270 teacher conditions, 972 KD runs and three native CE replay gates passed independent retained-result checks. See [verification.md](verification.md), [verification.json](verification.json) and [collapse_diagnostics.csv](collapse_diagnostics.csv) for collapse diagnostics, train-only choices and allocated training parameter counts.\n\nForm-2 performance gains against the Form-1 no-FM control do not isolate FM necessity without a feature/loss-matched no-FM Form-2 control. Fold coordinate/family variation also limits the OOF versus in-sample interpretation. Historical comparisons use different teacher training recipes.\n'
        main.write_text(text)


def run(allow_partial=False):
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    frozen=p.read(p.ROOT/'frozen.json');p.verify_frozen(frozen)
    records=[];selection=[];checked_teachers=0;checked_arms=0;bottleneck_dimensions={}
    for ds in p.DATASETS:
        for subject in range(9):
            for seed in p.SEEDS:
                out=p.folder('stepA',ds,subject,seed)
                if not p.completed(out):continue
                with np.load(out/'trials.npz',allow_pickle=False) as trials:y=trials['y_train']
                for teacher in p.TEACHERS:
                    stored=torch.load(out/(teacher+'_targets.pt'),map_location='cpu',weights_only=False)
                    info=stored['teacher'];audit=stored['audit']
                    bottleneck_dimensions[ds,subject,seed,teacher]=audit['phys']['phi_train'].shape[1]
                    if not info['parameter_immutability'] or info['teacher_optimizer']:
                        raise ValueError('Frozen teacher verification absent')
                    fold_coverage(audit['folds'],len(y))
                    for form in ('form1','form2'):
                        if family_choice(audit['oof_stats'],form)!=audit['choices'][form]:
                            raise ValueError('Full-fit head family differs from training OOF rule')
                        for fold in audit['folds']:
                            wd=fold['wd'][form] if isinstance(fold['wd'],dict) else fold['wd']
                            if family_choice(fold['inner_stats'][wd],form)!=fold['selection'][form]:
                                raise ValueError('Nested head family differs from inner train-only rule')
                        default='form1_proj_plus_res' if form=='form1' else 'form2_two_stage_bottleneck'
                        joint='form1_joint_ce_align' if form=='form1' else 'form2_joint_bottleneck'
                        selection.append(dict(dataset=ds,subject=subject,seed=seed,teacher=teacher,form=form,
                            selected=audit['choices'][form],default_oof_nll=audit['oof_stats'][default]['nll'],
                            joint_oof_nll=audit['oof_stats'][joint]['nll'],
                            default_oof_accuracy=audit['oof_stats'][default]['accuracy'],
                            joint_oof_accuracy=audit['oof_stats'][joint]['accuracy'],
                            nested_selected=[fold['selection'][form] for fold in audit['folds']],
                            rule='joint NLL gain >.01 nats and no OOF accuracy loss; train only'))
                    for variant,item in audit['full'].items():
                        for scope,z in (('insample',scores_from_item(item,'train')),('oof',audit['oof_logits'][variant])):
                            records.append(dict(dataset=ds,subject=subject,seed=seed,teacher=teacher,
                                variant=variant,scope=scope,**collapse_statistics(z,y)))
                    checked_teachers+=1
    max_error=0.;mismatch=0;zero_kd={};training_parameter_counts=[];native_shapes={}
    for pair,ds in p.CASES:
        student=pair.split('_')[1]
        for subject in range(9):
            for seed in p.SEEDS:
                reference=p.reference(frozen,student,ds,subject,seed)
                ru,ry,rpred=p.historical.prediction(reference['path'],student)
                for arm in p.ARMS[1:]:
                    out=p.folder('stepB',ds,subject,seed,pair)/arm
                    if not p.completed(out):continue
                    doc=p.read(out/'evaluation.json')
                    with np.load(out/'predictions.npz',allow_pickle=False) as z:
                        if not np.array_equal(z['uids'].astype(str),ru) or not np.array_equal(z['y'],ry):
                            raise ValueError('New arm ordered trial identity differs from its CE reference')
                        for key in ('main','aux','folded'):
                            if not np.array_equal(z[key],z[key+'_scores'].argmax(1)):
                                raise ValueError('Retained scores and predictions disagree')
                            if float((z[key]==ry).mean()*100)!=doc['metrics'][key]['accuracy']:
                                raise ValueError('Reported accuracy differs from retained predictions')
                    fold=doc['folding'];err=fold['max_fold_logit_diff']
                    if fold['alpha']!=.5 or not np.isfinite(err) or err>=1e-4 or any(fold[k]!=0 for k in
                        ('fold_pred_mismatches','extra_parameters','extra_inference_flops','hooks')):
                        raise ValueError('Invalid literal zero-overhead folding gate')
                    max_error=max(max_error,err);mismatch+=fold['fold_pred_mismatches'];checked_arms+=1
                    if (ds,student) not in native_shapes:
                        from experiments.bidir.ce_rng_replay import adapter
                        from collab.all45_nocam_vs_kd import classifier
                        device=torch.device('cpu');classes=2 if ds=='BNCI2014001' else 4
                        with f.initialization_rng(666,device):
                            native=adapter(student,ds,22,device).build(classes)
                        head=classifier(native,student)
                        native_shapes[ds,student]=(head.weight[0].numel(),head.weight.shape[0],
                                                   sum(v.numel() for v in native.parameters()))
                        del native
                    dimension,classes,native_count=native_shapes[ds,student]
                    if native_count!=fold['native_parameters']:raise ValueError('Native architecture parameter count changed')
                    width=(bottleneck_dimensions[ds,subject,seed,pair.split('_')[0]] if arm.startswith('form2') else
                           classes*(6 if arm=='physio_only_form1_folded' else 1 if arm=='frozen_fm_only_folded' else 7))
                    training_parameter_counts.append(dict(pair=pair,dataset=ds,subject=subject,seed=seed,arm=arm,
                        native_parameters=native_count,auxiliary_trainable_parameters=(dimension+1)*width,
                        classifier_input_dimension=dimension,auxiliary_output_dimension=width,
                        additional_inference_parameters=0,readout_trainable=False if arm.startswith('form2') else None))
    for student in ('ifnet','eegnet','adfcnn'):
        out=p.folder('parity','BNCI2014001',0,666,'cbramod_'+student)/'form1_oof_folded'
        if p.completed(out):
            doc=p.read(out/'evaluation.json');ref=p.reference(frozen,student,'BNCI2014001',0,666)
            ru,ry,rpred=p.historical.prediction(ref['path'],student)
            with np.load(out/'predictions.npz',allow_pickle=False) as z:
                if not np.array_equal(z['uids'].astype(str),ru) or not np.array_equal(z['y'],ry):
                    raise ValueError('Zero-KD gate trial identity differs')
                different=int((z['main']!=rpred).sum())
                deployed=int((z['folded']!=rpred).sum())
                if (different or deployed or doc['ce_prediction_mismatches']!=different or
                        doc['folded_prediction_mismatches_vs_ce']!=deployed or doc['folding']['alpha']!=0.):
                    raise ValueError('Zero-KD native/deployed CE mismatch')
            zero_kd[student]=dict(native_ce_mismatches=different,deployed_ce_mismatches=deployed,epochs=100,
                scope='KD disabled: auxiliary training/warmup disabled, alpha=0; native and deployed predictions equal retained CE.')
    complete=checked_teachers==270 and checked_arms==972 and len(zero_kd)==3
    if not complete and not allow_partial:raise ValueError('Independent verification requires all requested runs')
    path=require_report_output(p.REPORT/'collapse_diagnostics.csv');path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as stream:
        fields=list(records[0]) if records else ['status'];writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows(records)
    result=dict(complete=complete,teachers_checked=checked_teachers,arms_checked=checked_arms,
        max_fold_logit_diff=max_error,fold_pred_mismatches=mismatch,zero_kd=zero_kd,
        training_parameter_counts=training_parameter_counts,
        selection_records=selection,collapse_definition='Within-class centered-score variance / total centered-score variance; <1e-4 indicates class-template collapse. Constant scores are degenerate, not label memorization. Probability saturation is separate.',
        reader_sha256=f.sha(__file__),frozen_sha256=f.digest(frozen))
    f.write_json(require_report_output(p.REPORT/'verification.json'),result)
    if complete:
        result['exact_paired_comparisons_verified']=correct_paired_report()
        f.write_json(require_report_output(p.REPORT/'verification.json'),result)
    supplemental_report(result,records)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args();result=run(args.allow_partial)
    print({k:result[k] for k in ('complete','teachers_checked','arms_checked','max_fold_logit_diff')})


if __name__=='__main__':main()

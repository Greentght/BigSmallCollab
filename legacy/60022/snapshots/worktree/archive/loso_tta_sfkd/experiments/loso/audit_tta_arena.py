"""Read-only post-execution checks; never fits a model or rewrites fold outputs."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_k]='1'
import argparse
import json
from pathlib import Path
import numpy as np
from collab.sfkd_deft import fit_inductive_ea
from experiments.loso.run_tta_vs_sfkd_arena import (OUT,REPORT,load_npz,sha_file,implementation,
    load_data,regimes,regime_key,write_json,score)


def audit(root=OUT/'full',report=REPORT):
    memory={}
    checks=dict(completed_teacher_fits=0,completed_student_folds=0,eval_identity_checks=0,
        raw_regime_invariance_checks=0,exact_stress_split_checks=0,ea_subset_refit_checks=0,
        ce_exact_reference_checks=0,prediction_metric_checks=0,prior_residual_max=0.,
        feature_affine_algebra_error_max=0.,retained_model_files=0)
    current_implementation=implementation()
    for group in ('teachers','students'):
        for path in sorted((root/group).glob('*/*/subject_*/seed_*/result.json')):
            r=json.loads(path.read_text())
            if r['identity']['implementation']!=current_implementation:
                raise ValueError(f'code identity changed: {path}')
            prediction=path.with_name('predictions.npz')
            assert sha_file(prediction)==r['prediction_sha256']
            arrays=load_npz(prediction)
            ds,name,subject,seed=r['identity']['job']
            source=load_data(ds,memory)['source']
            splits=regimes(source,subject,seed)
            reference_eval=splits[0][3]
            raw_name='__eval__fm_raw' if group=='teachers' else '__A__sm_raw'
            raw=arrays[regime_key('balanced','none')+raw_name]
            for regime,polarity,ai,ei,sampling in splits:
                key=regime_key(regime,polarity)
                if key+'__adapt_indices' not in arrays:
                    continue
                np.testing.assert_array_equal(arrays[key+'__adapt_indices'],ai)
                np.testing.assert_array_equal(arrays[key+'__eval_indices'],ei)
                np.testing.assert_array_equal(ei,reference_eval)
                assert not set(ai)&set(ei)
                checks['eval_identity_checks']+=1
                checks['exact_stress_split_checks']+=regime=='imbalanced_75_25'
                np.testing.assert_array_equal(arrays[key+raw_name],raw)
                checks['raw_regime_invariance_checks']+=1
                if group=='students':
                    expected_ea=fit_inductive_ea(source.x[ai])
                    np.testing.assert_allclose(arrays[key+'__ea_inverse_root'],expected_ea,atol=1e-12,rtol=1e-12)
                    checks['ea_subset_refit_checks']+=1
                    diag=r['diagnostics'][key]
                    checks['prior_residual_max']=max(checks['prior_residual_max'],
                        diag['raw_prior_residual'],diag['ea_prior_residual'])
                    checks['feature_affine_algebra_error_max']=max(checks['feature_affine_algebra_error_max'],diag['feature_algebra_max_error'])
                else:
                    diag=json.loads(path.with_name(key+'.json').read_text())
                    checks['prior_residual_max']=max(checks['prior_residual_max'],diag['prior_residual'])
                    checks['feature_affine_algebra_error_max']=max(checks['feature_affine_algebra_error_max'],diag['penult_logit_algebra_max_error'])
            for row in r['records']:
                key=regime_key(row['regime'],row['polarity'])
                prefix='__eval__' if row['group']=='B' else '__A__' if row['group']=='A' else '__C__'+row['teacher']+'__'
                actual=score(arrays[key+'__y_eval'],arrays[key+prefix+row['method']])
                assert all(abs(actual[k]-row[k])<1e-9 for k in actual)
                checks['prediction_metric_checks']+=1
            if group=='students':
                checks['completed_student_folds']+=1
                v=r['verification']
                assert not v['config_diff']
                assert all(v[k] for k in ('initial_weights_identical','input_arrays_identical','shuffle_identical',
                                         'dropout_rng_identical','predictions_identical'))
                assert v['full_target_logit_max_abs_diff']==0.
                checks['ce_exact_reference_checks']+=1
            else:
                checks['completed_teacher_fits']+=1
    heavy=[str(p) for pattern in ('*.pt','*.pth','*.ckpt') for p in OUT.rglob(pattern)]
    checks['retained_model_files']=len(heavy)
    assert not heavy
    assert checks['prior_residual_max']<1e-5
    assert checks['feature_affine_algebra_error_max']<1e-3
    checks['status']='passed_for_all_completed_folds'
    checks['scope']='execution invariants; does not prove all possible leakage mechanisms absent'
    write_json(report/'verification_checks.json',checks,report=True)
    print(json.dumps(checks,indent=2))
    return checks


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.parse_args()
    audit()

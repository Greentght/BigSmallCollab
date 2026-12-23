"""Apply explicit per-job teacher optimizer values to the unchanged training kernel."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import argparse
import fcntl
import json
from pathlib import Path

from experiments.bidir.teacher_direction_protocol import (
    complete, runtime_config, settings, roots, fingerprint, digest, write_json)
from experiments.bidir.run_nine_tuning import run
from experiments.storage import require_external_output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,required=True); parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--smoke',action='store_true'); parser.add_argument('--stop-after',type=int)
    parser.add_argument('--baseline-parity',action='store_true'); parser.add_argument('--resource-marker',default='')
    args=parser.parse_args(); cfg=settings(); root,report=roots(cfg); out=require_external_output(args.folder)
    spec=json.loads((out/'job.json').read_text()); frozen=json.loads((root/'frozen.json').read_text())
    if fingerprint()[0]!=frozen['runtime_sha256'] or spec['frozen_hash']!=digest(frozen):
        raise ValueError('Frozen numerical identity changed')
    if digest({k:v for k,v in spec.items() if k!='id'})!=spec['id']:
        raise ValueError('Job digest differs')
    path=root/'final_manifest.json' if spec['stage']=='final' else report/f"manifest_{spec['stage']}.json"
    manifest=json.loads(path.read_text())
    if spec not in manifest['jobs']:
        raise ValueError('Job is outside the immutable manifest')
    if spec['stage']!='C':
        selection_path=report/('selection_D.json' if spec['stage']=='final' else 'selection_C.json')
        selection=json.loads(selection_path.read_text())
        if spec['selection_hash']!=digest(selection) or selection['test_data_used']:
            raise ValueError('Later stages require locked validation-only selection')
    if (args.stop_after or args.baseline_parity) and not args.smoke:
        parser.error('Diagnostic switches are smoke-only')
    if not args.smoke:
        if complete(root,spec):return
        if 'reuse' in spec:raise ValueError('A retained reference must never be retrained')
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(spec,runtime_config(cfg,spec),frozen,args.gpu,out,args.smoke,args.stop_after)
        if args.smoke and not args.stop_after:
            actual=json.loads((out/'evaluation.json').read_text())['identity']
            if (actual['big_training']['lr']!=spec['teacher_lr'] or
                    actual['big_training']['weight_decay']!=spec['teacher_weight_decay']):
                raise ValueError('Teacher overrides did not reach the actual optimizer')
            if actual['directional_loss_parameters']!=dict(big_DS=spec['alpha_big'],small_DS=spec['alpha'],
                big_from_small_KL=spec['weight_big'],small_from_big_KL=spec['weight'],temperature=spec['temperature']):
                raise ValueError('Directional coefficients were not applied')
        if args.baseline_parity:
            if spec['stage']!='C' or spec['profile']!='C0':raise ValueError('Baseline parity requires C0')
            reference=out/'direct_reference';reference.mkdir(exist_ok=True)
            run(spec,cfg,frozen,args.gpu,reference,True)
            if json.loads((out/'evaluation.json').read_text())!=json.loads((reference/'evaluation.json').read_text()):
                raise ValueError('Explicit baseline override differs from the direct baseline')
            write_json(out/'baseline_parity.json',dict(status='passed'))


if __name__=='__main__':main()

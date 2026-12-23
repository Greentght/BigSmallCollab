"""Validate a locked full-DML-DS parameter job and run its native-batch worker."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key]='1'

import argparse
import fcntl
import json
from pathlib import Path

from experiments.bidir.param_batch1_protocol import (
    complete,digest,fingerprint,roots,settings)
from experiments.bidir.run_nine_tuning import run
from experiments.storage import require_external_output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,required=True);parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--stop-after',type=int)
    parser.add_argument('--resource-marker',default='')
    args=parser.parse_args();cfg=settings();root,report=roots(cfg)
    out=require_external_output(args.folder);spec=json.loads((out/'job.json').read_text())
    frozen=json.loads((root/'frozen.json').read_text())
    if spec['frozen_hash']!=digest(frozen) or fingerprint()[0]!=frozen['runtime_sha256']:
        raise ValueError('First-batch numerical protocol changed')
    if digest({k:v for k,v in spec.items() if k!='id'})!=spec['id']:raise ValueError('Job digest differs')
    if args.stop_after and not args.smoke:parser.error('Short runs are smoke-only')
    if spec['phase']=='final':
        manifest=json.loads((root/'final_manifest.json').read_text())
        if (spec not in manifest['jobs'] or spec['selection_hash']!=manifest['selection_hash'] or
                digest(manifest['selection'])!=manifest['selection_hash']):
            raise ValueError('Final test requires a frozen validation-only selection')
    elif spec not in json.loads((report/'manifest.json').read_text())['jobs']:
        raise ValueError('Job is outside the first-batch manifest')
    if not args.smoke and complete(root,spec):return
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(spec,cfg,frozen,args.gpu,out,args.smoke,args.stop_after)


if __name__=='__main__':main()

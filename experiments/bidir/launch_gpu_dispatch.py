"""Run existing few-shot controllers under the user-requested resource-only policy."""
from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[key]='1'

import argparse
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--queue',choices=['at','teacher'],required=True)
    args=parser.parse_args()
    if args.queue=='at':
        from experiments.bidir import queue_tuned_at as queue
    else:
        from experiments.bidir import queue_teacher_direction as queue
    from experiments.bidir.gpu_dispatch import activate
    activate(queue,args.queue)
    sys.argv=[sys.argv[0]]
    queue.main()


if __name__=='__main__':main()

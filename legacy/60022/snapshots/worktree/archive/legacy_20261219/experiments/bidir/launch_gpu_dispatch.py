"""Launch active WCC and matched-control queues with the shared GPU policy."""
from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[key]='1'

import argparse
import importlib
import sys

ACTIVE_QUEUES = {
    'aux_fc_kd_folded': 'queue_aux_fc_kd_folded',
    'direct_fc_kd': 'queue_direct_fc_kd',
    'p300_ssvep_wcc_perwin': 'queue_p300_ssvep_wcc_perwin',
    'p300_ssvep_wcc_v4': 'queue_p300_ssvep_wcc_v4',
    'window_class_cam_kd': 'queue_window_class_cam_kd',
    'window_class_cam_kd_v2': 'queue_window_class_cam_kd_v2',
    'wcc_final': 'queue_wcc_final',
    'wcc_head_controls': 'queue_wcc_head_controls',
    'wcc_no_cam': 'queue_wcc_no_cam',
    'wcc_reparam_control': 'queue_wcc_reparam_control',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue', choices=sorted(ACTIVE_QUEUES), required=True)
    parser.add_argument('queue_args', nargs=argparse.REMAINDER,
                        help='arguments forwarded to the selected active queue')
    args=parser.parse_args()
    queue = importlib.import_module('experiments.bidir.' + ACTIVE_QUEUES[args.queue])
    sys.argv = [sys.argv[0], *args.queue_args]
    queue.main()


if __name__=='__main__':main()

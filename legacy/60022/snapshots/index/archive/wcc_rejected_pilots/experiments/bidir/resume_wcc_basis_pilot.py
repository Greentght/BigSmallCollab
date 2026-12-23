"""Resume WCC-Basis pilot queue using frozen dispatch_batch and standalone summarizer."""
from __future__ import annotations

import os
for _key in (
    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
    'BIGSMALLCOLLAB_CPU_THREADS',
):
    os.environ[_key] = '1'

import argparse
import fcntl

from experiments.bidir import queue_wcc_basis_pilot as q
from experiments.bidir import summarize_wcc_basis_pilot as summarizer
from experiments.bidir import wcc_basis_pilot_protocol as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--own-host-cap', type=int, default=6)
    parser.add_argument('--max-per-gpu', type=int, default=2)
    parser.add_argument('--poll-seconds', type=float, default=10.0)
    parser.add_argument('--arms', nargs='+', choices=p.ARMS, default=list(p.ARMS))
    args = parser.parse_args()

    if not 1 <= args.workers <= 4:
        raise ValueError('Shared-server policy requires 1 <= --workers <= 4')
    if args.poll_seconds < 10.0:
        raise ValueError('Shared-server policy requires --poll-seconds >= 10')

    p.ROOT.mkdir(parents=True, exist_ok=True)
    with (p.ROOT / 'queue.lock').open('a') as qlock:
        fcntl.flock(qlock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = p.read(p.ROOT / 'frozen.json')
        p.verify_frozen(frozen)
        active = q.recover(frozen)

        # Ensure parity gate is verified (reuses already completed 3/3 jobs).
        q.dispatch_batch(
            p.parity_jobs(),
            frozen,
            args.workers,
            args.poll_seconds,
            'parity_gate',
            active,
            max_per_gpu=args.max_per_gpu,
            own_host_cap=args.own_host_cap,
        )
        summarizer.build_report()

        for arm in args.arms:
            for pair, ds in p.CASES:
                stage = f'{arm}:{pair}:{ds}'
                specs = p.all_jobs(arms=(arm,), cases=((pair, ds),))
                print(f'[queue] Starting cell {stage} ({len(specs)} jobs)', flush=True)
                q.dispatch_batch(
                    specs,
                    frozen,
                    args.workers,
                    args.poll_seconds,
                    stage,
                    active,
                    max_per_gpu=args.max_per_gpu,
                    own_host_cap=args.own_host_cap,
                )
                summarizer.build_report()
                print(f'[queue] Completed cell {stage}; report refreshed.', flush=True)


if __name__ == '__main__':
    main()

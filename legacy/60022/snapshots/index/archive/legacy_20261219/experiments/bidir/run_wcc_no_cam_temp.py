"""Route temperature identities into the byte-identical retained WCC numerical runner."""
from experiments.bidir import run_window_class_cam_kd as runner  # Thread limits precede NumPy.
import argparse
from contextlib import contextmanager
import fcntl
from functools import partial
from pathlib import Path
import sys
from types import ModuleType
import experiments.bidir as package
from experiments.bidir import wcc_no_cam_temp_protocol as p
from experiments.storage import require_external_output


@contextmanager
def protocol_route(condition):
    # Only routing/identity changes; do not edit the historical runner or protocol.
    name = 'experiments.bidir.wcc_no_cam_protocol'
    original = sys.modules[name]
    original_attr = package.wcc_no_cam_protocol
    adapter = ModuleType(name)
    adapter.__dict__.update(vars(p))
    adapter.job = partial(p.job, condition=condition)
    sys.modules[name] = adapter
    package.wcc_no_cam_protocol = adapter
    try:
        yield
    finally:
        sys.modules[name] = original
        package.wcc_no_cam_protocol = original_attr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', required=True)
    parser.add_argument('--gpu', required=True, type=int)
    args = parser.parse_args()
    out = require_external_output(Path(args.folder))
    spec = p.read(out / 'job.json')
    if spec not in p.all_jobs() or out != p.folder(spec):
        raise ValueError('Job outside authorized temperature experiment')
    frozen = p.read(p.ROOT / 'frozen.json')
    p.verify_frozen(frozen)
    module = p.expected_module(frozen, spec)
    with (out / 'run.lock').open('a') as lock, protocol_route(spec['condition']):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner.run_job(spec['pair'], spec['dataset'], spec['subject'], spec['seed'], args.gpu, out,
            recipe='no_cam', **{k: module[k] for k in ('target_mode', 'temperature', 'kd_weight',
                                                     'warmup_epochs', 'ramp_epochs', 'cam_weight')})


if __name__ == '__main__':
    main()

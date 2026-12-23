"""Resume frozen training independently of the parameter catalog's display schema."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import json
import subprocess
import sys
from types import SimpleNamespace

from experiments.bidir import param_batch2_protocol as protocol
from experiments.bidir import queue_param_batch2 as queue


def install():
    root, _ = protocol.roots(protocol.settings()); frozen = json.loads((root / 'frozen.json').read_text())
    audit = json.loads((root / 'parameter_format_audit.json').read_text())
    snapshot = root / 'frozen_preserved_recipes.yaml'
    key = str(protocol.RECIPES.relative_to(protocol.ROOT))
    if protocol.sha(__file__) != audit['continuation_code_sha256'] or protocol.sha(snapshot) != frozen['code_sha256'][key]:
        raise ValueError('Audited continuation code or original metadata snapshot changed')
    raw_fingerprint = protocol.fingerprint

    def snapshot_fingerprint():
        # The kernel never reads this catalog. Its original metadata input is
        # represented by the immutable snapshot; every numerical file still hashes normally.
        _, files = raw_fingerprint(); files[key] = protocol.sha(snapshot)
        runtime = protocol.digest(files)
        if runtime != frozen['runtime_sha256']:
            raise ValueError('A numerical training dependency changed')
        return runtime, files

    protocol.fingerprint = snapshot_fingerprint; queue.fingerprint = snapshot_fingerprint
    snapshot_fingerprint()
    original_popen = subprocess.Popen

    def launch(command, *args, **kwargs):
        if isinstance(command, list) and '-m' in command:
            index = command.index('-m') + 1
            if command[index] == 'experiments.bidir.queue_param_batch2':
                command = list(command); command[index] = 'experiments.bidir.continue_dml_parameters'
        return original_popen(command, *args, **kwargs)

    queue.subprocess = SimpleNamespace(**{**vars(subprocess), 'Popen': launch})


if __name__ == '__main__':
    try:
        install(); queue.main()
    except Exception as exc:
        if '--folder' not in sys.argv:
            _, report = protocol.roots(protocol.settings()); path = report / 'controller.json'
            previous = json.loads(path.read_text()) if path.exists() else {}
            protocol.write_json(path, {**previous, 'stage': 'error', 'error': f'{type(exc).__name__}: {exc}'})
        raise

"""Continue the unchanged local search using its immutable registry snapshot."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import yaml

from experiments.bidir import param_batch2_protocol as protocol
from experiments.bidir import queue_param_batch2 as queue
from experiments.bidir import record_dml_successes as registry_module
from experiments.bidir.record_dml_successes import validate_extension


def install():
    root, _ = protocol.roots(protocol.settings())
    frozen = json.loads((root / 'frozen.json').read_text())
    snapshot = root / 'frozen_preserved_recipes.yaml'
    key = str(protocol.RECIPES.relative_to(protocol.ROOT))
    expected = frozen['code_sha256'][key]
    if protocol.sha(snapshot) != expected:
        raise ValueError('Frozen four-recipe snapshot changed')
    audit = json.loads((root / 'registry_extension_audit.json').read_text())
    if (audit['resume_wrapper_sha256'] != protocol.sha(__file__) or
            audit['registry_exporter_sha256'] != protocol.sha(registry_module.__file__)):
        raise ValueError('Audited metadata-only continuation entry changed')
    original = yaml.safe_load(snapshot.read_text())
    raw_fingerprint = protocol.fingerprint

    def snapshot_fingerprint():
        # Training never consumes the mutable registry. Keep its original metadata
        # input as the exact frozen snapshot; all code/config files still hash normally.
        if protocol.sha(protocol.RECIPES) != audit['expanded_registry_sha256']:
            raise ValueError('Expanded registry differs from the audited append-only extension')
        validate_extension(original, yaml.safe_load(protocol.RECIPES.read_text()))
        _, files = raw_fingerprint()
        files[key] = protocol.sha(snapshot)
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
                command = list(command); command[index] = 'experiments.bidir.resume_dml_registry'
        return original_popen(command, *args, **kwargs)

    # Change only this queue's worker entry; standard subprocess and other queues stay intact.
    queue.subprocess = SimpleNamespace(**{**vars(subprocess), 'Popen': launch})


if __name__ == '__main__':
    try:
        install()
        queue.main()
    except Exception as exc:
        if '--folder' not in sys.argv:
            _, report = protocol.roots(protocol.settings())
            path = report / 'controller.json'
            previous = json.loads(path.read_text()) if path.exists() else {}
            protocol.write_json(path, {**previous, 'stage': 'error',
                                      'error': f'{type(exc).__name__}: {exc}'})
        raise

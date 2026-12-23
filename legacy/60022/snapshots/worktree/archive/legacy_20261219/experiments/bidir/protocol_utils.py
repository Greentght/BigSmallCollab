"""Small active helpers shared by fixed-protocol and WCC experiments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_LEGACY_SOURCE_HASHES = {
    'experiments/bidir/run_mirepnet_fewshot_8_30.py':
        '1646458d922d025e36c4c94ab2aef849d734cb6a6a5f981c62e6a9bcedf810b6',
    'experiments/bidir/fixed_fewshot.py':
        '40eb6205c43bbda6c1b2929789110f8b23adc31a5243895e3608ecb62b9df449',
    'models/__init__.py':
        'baff15b87a59412f058489564144e9d1cd9a97abe3ef6548c154ffbe99bbe2a0',
    'experiments/bidir/run_multiblock_temporal_attn.py':
        '51d156767ea40dabb5584a2e44344e8ca13772e08b33772e666d0a15209e1d70',
    'experiments/bidir/standalone_modules_protocol.py':
        'ff021416e89bcc60bdd06caab38eb5ffff5a5c30f48c6a0c99b7309c6a307bd6',
    'experiments/bidir/cam_ce_protocol.py':
        '86929b9aaadde0dfaa9fa3d8894a3543177df878930b63297fc084e1d1af16f0',
    'experiments/bidir/run_cam_ce.py':
        '54441a84222b95934d7d5e077f484b997b793fb32e9e5f71d5ada5469066866f',
    'experiments/bidir/queue_nine_tuning.py':
        '1339dd2e6178ae6d14877b885eb3a3effbb844a73b0d71191da4c63c7613ad48',
    'experiments/bidir/nine_tuning_protocol.py':
        '64bf1b37d44c5ccbda529242599b1d51093e02f22c85448c5f8aa5cc6a033b56',
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + '\n')
    temporary.replace(path)


def verify_code_hashes(code_hashes, *, allow_historical=False, changed_paths=(),
                       evidence_manifest=None, evidence_sha256=None):
    """Verify current source hashes, with narrow support for archived history.

    Reports may validate old predictions after their training runner has been
    archived. In that mode, missing sources are accepted only when their exact
    hash is recorded by a verified retained source manifest or an explicit
    legacy source record.
    """
    archived_sources = {}
    if allow_historical and evidence_manifest is not None and evidence_sha256:
        evidence_manifest = Path(evidence_manifest)
        if sha(evidence_manifest) != evidence_sha256:
            raise ValueError('Retained historical source manifest changed')
        document = json.loads(evidence_manifest.read_text())
        archived_sources = document.get('frozen', {}).get('code_sha256', {})
    changed_paths = set(changed_paths)
    for relative, expected in code_hashes.items():
        path = ROOT / relative
        if allow_historical and archived_sources.get(relative) == expected:
            continue
        if not path.is_file():
            if allow_historical and _LEGACY_SOURCE_HASHES.get(relative) == expected:
                continue
            raise ValueError('Frozen source is missing: ' + relative)
        if sha(path) != expected:
            if (allow_historical and
                    (relative in changed_paths or _LEGACY_SOURCE_HASHES.get(relative) == expected)):
                continue
            raise ValueError('Frozen source changed: ' + relative)


def ramp(epoch: int, warmup_epochs: int, ramp_epochs: int) -> float:
    if ramp_epochs <= 0:
        return 1.0 if epoch > warmup_epochs else 0.0
    return min(1.0, max(0.0, (epoch - warmup_epochs) / float(ramp_epochs)))


def gradient_probe(main, auxiliary, model) -> dict:
    import torch
    from torch.nn import functional as F

    name, param = next((n, v) for n, v in model.named_parameters() if v.requires_grad and v.ndim >= 2)
    a = torch.autograd.grad(main, param, retain_graph=True, allow_unused=True)[0]
    b = torch.autograd.grad(auxiliary, param, retain_graph=True, allow_unused=True)[0]
    if a is None or b is None:
        return dict(parameter=name, main_gradient_present=a is not None, auxiliary_gradient_present=b is not None)
    a, b = a.detach().flatten(), b.detach().flatten()
    an, bn = float(a.norm()), float(b.norm())
    return dict(
        parameter=name,
        main_gradient_norm=an,
        auxiliary_gradient_norm=bn,
        cosine=float(F.cosine_similarity(a[None], b[None])[0]) if an > 0 and bn > 0 else None,
        auxiliary_to_main_ratio=bn / an if an > 0 else None,
        scope='calibration_training_batch_not_validation',
    )


def load_ce_reference(dataset: str, model_name: str, subject: int, seed: int) -> dict:
    """Load a fixed CE record without importing a retired experiment runner."""
    from experiments.bidir import fixed_fewshot as fixed
    from experiments.storage import REPORTS_ROOT

    parameters_path = ROOT / 'configs/experiments/fewshot_ce_fixed.yaml'
    registry_path = REPORTS_ROOT / 'fixed_ce_reference_v1/source_registry.json'
    ce_params = fixed.parameter_yaml(parameters_path)
    registry = json.loads(registry_path.read_text())
    if fixed.digest(ce_params) != registry['parameter_sha256']:
        raise ValueError('Current CE parameters and retained registry differ')
    for record in registry['records']:
        if (record['dataset'], record['model'], record['subject'], record['seed']) == (
                dataset, model_name, subject, seed):
            path = Path(record['path'])
            if fixed.sha(path) != record['evaluation_sha256']:
                raise ValueError('Retained CE evaluation changed')
            document = json.loads(path.read_text())
            parameters = ce_params[dataset][fixed.NAMES[model_name]]
            if fixed.digest(parameters) != record['parameter_sha256']:
                raise ValueError('CE entry hash mismatch')
            return {**record, 'identity': document['identity'], 'parameters': parameters}
    raise KeyError(f'Missing CE reference for {(dataset, model_name, subject, seed)}')


def pair_label(pair: str) -> str:
    from experiments.bidir.fixed_fewshot import NAMES

    return '-'.join(NAMES[name] for name in pair.split('_'))


def standalone_cam_folder(job: dict, smoke: bool = False) -> Path:
    from experiments.storage import RESULTS_ROOT, require_external_output

    root = require_external_output(RESULTS_ROOT / 'bidir' / 'standalone_ce_modules_100_v1')
    return root / ('smoke' if smoke else 'runs') / job['id']


def save_state(path, value):
    import os
    import torch

    path = Path(path)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    try:
        torch.save(value, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)

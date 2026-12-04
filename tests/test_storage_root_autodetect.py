"""Verify cross-server SHARED_DATA_ROOT env override and /data1/llx <-> /data/llx mapping."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _probe(env_root: str, query_path: str) -> tuple[str, str, str]:
    env = dict(os.environ)
    env['BIGSMALLCOLLAB_DATA_ROOT'] = env_root
    code = (
        "import config; from experiments import storage; "
        f"print(storage.SHARED_DATA_ROOT); print(config.WEIGHTS_DIR); print(storage.external_path({query_path!r}))"
    )
    out = subprocess.check_output([sys.executable, '-B', '-c', code], cwd=ROOT, env=env, text=True)
    lines = [line.strip() for line in out.strip().splitlines()]
    return lines[0], lines[1], lines[2]


def test_env_override_to_7002_root_remaps_60022_paths():
    root, weights, mapped = _probe('/data/llx', '/data1/llx/BNCI2014001/wide_fre_band/X.npy')
    assert root == '/data/llx'
    assert weights == '/data/llx/pre_weight'
    assert mapped == '/data/llx/BNCI2014001/wide_fre_band/X.npy'


def test_env_override_to_60022_root_remaps_7002_paths():
    root, weights, mapped = _probe('/data1/llx', '/data/llx/pre_weight/neurogpt/tMatrix_value.npy')
    assert root == '/data1/llx'
    assert weights == '/data1/llx/pre_weight'
    assert mapped == '/data1/llx/pre_weight/neurogpt/tMatrix_value.npy'

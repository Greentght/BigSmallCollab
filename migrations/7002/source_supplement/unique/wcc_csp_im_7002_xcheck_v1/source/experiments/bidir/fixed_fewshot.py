"""Shared initialization, randomness, splitting, and input protocol for new methods."""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import yaml

from experiments.storage import resolve_local_file

import config
from experiments.bidir.run_mirepnet_fewshot_8_30 import (
    ModelRNG, data_for, prepare_teacher, state_hash, uid_hash,
)
from experiments.finetune.run_neurogpt_loso import DEFAULT_CONFIG, _load_spec, _adapter_for

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / 'configs/protocols/fewshot_fixed.yaml'
NAMES = {'cbramod': 'CBraMod', 'mirepnet': 'MIRepNet', 'neurogpt': 'NeuroGPT',
         'ifnet': 'IFNet', 'eegnet': 'EEGNet', 'adfcnn': 'ADFCNN'}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(resolve_local_file(Path(path)).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + '\n')
    temporary.replace(path)


class UniqueLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError(f'Duplicate YAML parameter key: {key}')
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def parameter_yaml(path):
    doc = yaml.load(Path(path).read_text(), Loader=UniqueLoader)
    banned = {'results', 'scores', 'accuracy', 'balanced_accuracy', 'history',
              'search_history', 'provenance', 'source_registry', 'output_root', 'report_root'}

    def walk(value):
        if isinstance(value, dict):
            if banned.intersection(value):
                raise ValueError('Parameter YAML cannot contain results, history, or artifact paths')
            for child in value.values(): walk(child)
        elif isinstance(value, list):
            for child in value: walk(child)
    walk(doc)
    return doc


def load_protocol():
    p = parameter_yaml(PROTOCOL)
    if (p['seeds'] != [666, 667, 668] or p['calibration_fraction'] != .3 or
            p['test_fraction'] != .7 or p['randomness'] != 'model_isolated_streams_v1' or
            p['cpu_threads'] != 1 or p['dataloader_workers'] != 0 or
            p['sample_rate'] != 250 or p['time_seconds'] != 4.):
        raise ValueError('Unsupported fixed few-shot protocol')
    return p


@contextmanager
def initialization_rng(seed, device):
    """Restore CPU and the current CUDA generator; never reseed other GPUs."""
    devices = [device.index] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed(seed)
        yield


def build_model(name, dataset, channels, classes, seed, device, protocol):
    from models import get_adapter
    model_seed = seed + protocol['model_seed_offsets'][name]
    with initialization_rng(model_seed, device):
        if name == 'neurogpt':
            exp, spec, _ = _load_spec(DEFAULT_CONFIG, dataset)
            adapter, _ = _adapter_for(dataset, channels, device, exp, spec)
        else:
            cfg = config.load_model_config(name, dataset, 'fewshot')
            cfg.update(in_channels=45 if name == 'mirepnet' else channels,
                       samples=1000, skip_preprocess=name == 'mirepnet')
            adapter = get_adapter(name, device=device, dataset_name=dataset, **cfg)
        model = adapter.build(classes)
    rng = ModelRNG(model_seed + protocol['model_dropout_seed_offset'], device)
    identity = dict(implementation=protocol['randomness'], model_seed_offset=protocol['model_seed_offsets'][name],
                    model_dropout_seed_offset=protocol['model_dropout_seed_offset'],
                    shuffle_seed_offset=protocol['shuffle_seed_offset'],
                    initial_model_sha256=state_hash(model))
    return adapter, model, rng, identity


def prepare_input(name, dataset, split, adapter):
    if name == 'mirepnet':
        cal, test, ea = prepare_teacher(dataset, split, adapter)
        details = dict(policy='broadband_250Hz_8_30Hz_order4_filtfilt_calibration_EA_pad45',
                       ea_sha256=ea, fit_trials='calibration_only')
    else:
        cal, test = split['x_cal_raw'], split['x_test_raw']
        details = dict(policy='configured_native_adapter', config=adapter.cfg)
    return adapter.preprocess(cal), adapter.preprocess(test), details


def array_sha(value):
    array = np.ascontiguousarray(value)
    hasher = hashlib.sha256()
    hasher.update(str(array.dtype).encode())
    hasher.update(str(array.shape).encode())
    hasher.update(array.tobytes())
    return hasher.hexdigest()

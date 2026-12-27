import numpy as np
import pytest
import torch

from experiments import mi as fixed
from experiments import rng
from experiments.loso import runner


class _Adapter:
    def __init__(self, name):
        self.name = name

    def build(self, classes):
        return torch.nn.Linear(3, classes)


def test_legacy_pair_cpu_build_is_inference_only(monkeypatch):
    calls = []

    def make_adapter(name, dataset, channels, device, native):
        calls.append(name)
        return _Adapter(name)

    monkeypatch.setattr(rng, "adapter", make_adapter)
    before = torch.get_rng_state().clone()
    native = {
        "randomness": {
            "implementation": "legacy_pair_global_stream_v1",
            "anchor_head_dropout": 0.1,
        }
    }
    reference = {
        "identity": {"pair": "mirepnet_eegnet"},
        "parameters": native,
    }
    split = {"x_cal_raw": np.zeros((4, 22, 1000), dtype=np.float32)}

    adapter, model, stream, details = rng.build(
        "eegnet", "BNCI2014001", split, 2, 666, torch.device("cpu"), reference
    )

    assert calls == ["mirepnet", "eegnet"]
    assert adapter.name == "eegnet"
    assert model.in_features == 3
    assert details["runtime"] == "cpu_inference_only"
    assert details["initial_model_sha256"] == fixed.state_hash(model)
    assert torch.equal(torch.get_rng_state(), before)
    with pytest.raises(RuntimeError, match="CPU inference only"):
        with stream.use(1):
            pass


def test_cpu_training_rejects_legacy_cuda_rng_before_creating_run(monkeypatch):
    monkeypatch.setenv("TMUX", "test-session")
    monkeypatch.setattr(runner, "preflight", lambda plan, device_kind: {})
    plan = {
        "native": {
            "eegnet": {
                "randomness": {
                    "implementation": "legacy_pair_global_stream_v1"
                }
            }
        }
    }
    entry = {
        "run_id": "cpu-legacy-guard",
        "resolved_plan": plan,
        "entry_sha256": runner.digest(plan),
    }

    with pytest.raises(ValueError, match="requires CUDA for training"):
        runner.run_entry(entry, confirm=True, device_kind="cpu")

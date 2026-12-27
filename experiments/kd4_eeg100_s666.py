"""BNCI2015001 EEGNet 100-epoch continuation of the ordered KD4 recipe."""
import copy
from . import kd4_ordered as original
from . import kd4_eeg100 as previous
from .registry import digest, require

DATASET = "BNCI2015001"
SOURCE = "ordered_bnci_kd4_eeg100_s666_v1"
METHODS = original.METHODS
TEACHERS = original.TEACHERS

def plan(method, dataset, key, subject, seed):
    require(dataset == DATASET and key.endswith("_eegnet") and seed in (666, 667, 668)
            and 1 <= subject <= 12, "unsupported EEGNet 100-epoch seed-matched fold")
    p = copy.deepcopy(previous.plan(method, dataset, key, subject, 0))
    old_hash = p.pop("config_sha256")
    p.pop("subject")
    p.pop("seed")
    p["protocol"] = dict(p["protocol"], seeds=[666, 667, 668])
    p["source"] = SOURCE
    p["source_config_sha256"] = old_hash
    p["config_sha256"] = digest(p)
    return dict(p, subject=subject, seed=seed)

def checked_plan(p):
    expected = plan(*(p[k] for k in ("method", "dataset", "key", "subject", "seed")))
    require(digest(expected) == digest(p), "EEGNet 100-epoch plan changed")
    return expected

run = original.run

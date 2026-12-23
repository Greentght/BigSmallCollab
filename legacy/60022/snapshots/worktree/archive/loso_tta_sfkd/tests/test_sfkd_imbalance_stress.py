"""Scientific controls and arithmetic of the isolated imbalance stress test."""
import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
import copy
import hashlib
import inspect
from unittest.mock import patch
import numpy as np
import pytest
import torch
from torch import nn
from diagnostics import sfkd_imbalance_stress as run

run.configure()


def alignment_fixture():
    uid = np.array([f"d|sub-0|run-0|event-{i:04d}|class-{i%2}" for i in range(120)])
    opaque = np.array([hashlib.sha256(x.encode()).hexdigest() for x in uid[:60]])
    y = np.arange(120) % 2
    cloud = dict(trial_uid=uid, y=y, subjects=np.zeros(120, dtype=int))
    evaluation = dict(adapt_trial_uid=uid[:60], trial_uid=uid[60:], y=y[60:])
    target = dict(opaque_uid=opaque, logits_adapt=np.zeros((60, 2)), source_train_logit_mean=np.ones(2))
    prediction = dict(adapt_uid_opaque=opaque, logits_adapt=target["logits_adapt"].copy(),
                      logits_eval=np.zeros((60, 2)), source_train_logit_mean=np.ones(2),
                      trial_uid=uid[60:], y=y[60:])
    edge = dict(opaque_uid=opaque, subjects=np.zeros(60, dtype=int))
    return evaluation, cloud, target, prediction, edge


def test_exact_uid_mapping_not_assumed_cloud_order():
    e, c, t, p, a = alignment_fixture()
    # Interleaved other-subject records must not affect exact UID lookup.
    for k in ("trial_uid", "y", "subjects"):
        c[k] = np.concatenate([c[k], c[k]])
    c["trial_uid"][120:] = [f"other|run-0|event-{i:04d}" for i in range(120)]
    c["subjects"][120:] = 1
    order = np.ravel(np.column_stack((np.arange(120), np.arange(120, 240))))
    c = {k: v[order] for k, v in c.items()}
    np.testing.assert_array_equal(run.verify_alignment(e, c, t, p, a, 0), np.arange(60)%2)


@pytest.mark.parametrize("which,key", [(0,"adapt_trial_uid"), (0,"trial_uid"), (0,"y"),
    (1,"trial_uid"), (1,"subjects"), (2,"opaque_uid"), (2,"logits_adapt"),
    (3,"adapt_uid_opaque"), (3,"trial_uid"), (3,"y"), (4,"opaque_uid"), (4,"subjects")])
def test_alignment_rejects_every_boundary_mismatch(which, key):
    f = copy.deepcopy(alignment_fixture())
    v = f[which][key]
    v[0] = "corrupt" if v.dtype.kind in "US" else v[0] + 1
    with pytest.raises(ValueError):
        run.verify_alignment(*f, 0)


@pytest.mark.parametrize("part,total", [("A",100), ("B",5)])
def test_exact_m30_sampling_symmetry_reproducibility(part, total):
    y = np.r_[np.zeros(29, dtype=int), np.ones(31, dtype=int)]
    subsets = run.sample_subsets(y, "BNCI2014001", 0, 666, part)
    assert len(subsets) == total
    assert subsets == run.sample_subsets(y, "BNCI2014001", 0, 666, part)
    assert subsets != run.sample_subsets(y, "BNCI2014001", 0, 667, part)
    for s in subsets:
        idx = np.array(s["indices"])
        assert len(idx) == len(set(idx)) == 30
        assert set(idx[y[idx]==0]).isdisjoint(idx[y[idx]==1])
        np.testing.assert_array_equal(np.bincount(y[idx], minlength=2), s["counts"])
        major, minor = run.RATIOS[s["ratio"]]
        assert sorted(s["counts"]) == [minor,major]
    for ratio in set(s["ratio"] for s in subsets):
        subset = [s for s in subsets if s["ratio"] == ratio]
        if ratio == "50:50":
            assert len(subset) == (20 if part == "A" else 1)
            assert all(s["majority"] is None for s in subset)
        else:
            assert [s["majority"] for s in subset].count(0) == (10 if part == "A" else 1)
            assert [s["majority"] for s in subset].count(1) == (10 if part == "A" else 1)


def test_centering_exact_subset_only_zero_eval_leakage():
    z = np.arange(120, dtype=np.float32).reshape(60,2)**2
    idx = list(range(30))
    mu = np.array([2.,-4.], dtype=np.float32)
    expected = z[idx] - z[idx].mean(0) + mu
    with patch.object(run, "center_logits", wraps=run.center_logits) as center:
        result = run.prepare_targets(z, idx, mu, True)
        np.testing.assert_array_equal(result, expected)
        assert center.call_count == 1
        np.testing.assert_array_equal(center.call_args.args[0], z[idx])
        np.testing.assert_array_equal(center.call_args.args[1], z[idx])
    changed = z.copy()
    changed[30:] += 1e6
    np.testing.assert_array_equal(run.prepare_targets(changed, idx, mu, True), result)
    np.testing.assert_array_equal(run.prepare_targets(z, idx, mu, False), z[idx])
    for fn in (run.prepare_targets, run.fit_student, run.train_pair):
        assert not any("eval" in k or k in ("y", "labels", "y_adapt") for k in inspect.signature(fn).parameters)
    eval_z = np.array([[2.,-1.], [4.,7.]])
    centered = run.center_logits(eval_z, z[idx], mu)
    np.testing.assert_array_equal(centered, eval_z - z[idx].mean(0) + mu)
    eval_changed = eval_z.copy(); eval_changed[1] += 1000
    np.testing.assert_array_equal(run.center_logits(eval_changed, z[idx], mu)[0], centered[0])


class TinyStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(3,8), nn.Dropout(.5), nn.Linear(8,2))

    def forward(self, x, return_features=False):
        z = self.head(x)
        return (x,z) if return_features else z


def test_paired_initialization_shuffle_dropout_and_changed_targets():
    x = torch.arange(90, dtype=torch.float32).reshape(30,3)/90
    opaque = np.array([hashlib.sha256(str(i).encode()).hexdigest() for i in range(30)])
    adapt = run.UnlabeledAdapt(x, np.zeros(30,dtype=int), opaque, 0)
    z = np.column_stack((np.linspace(0,3,30),np.zeros(30))).astype(np.float32)
    initial, actual_rng = [], []
    original = run.fit_student
    def observed(factory, *args, **kwargs):
        def capture():
            m = factory()
            initial.append(copy.deepcopy(m.state_dict()))
            return m
        result = original(capture,*args,**kwargs)
        actual_rng.append(result[1])
        return result
    with patch.object(run,"fit_student",side_effect=observed):
        pair, anchor = run.train_pair(TinyStudent, adapt, z, list(range(30)),
                                      np.array([-.2,.4],dtype=np.float32), 666, epochs=3)
    assert actual_rng[0] == actual_rng[1] == anchor
    for k in initial[0]:
        assert torch.equal(initial[0][k],initial[1][k])
    assert run.state_hash(pair[run.MODES[0]][0]) != run.state_hash(pair[run.MODES[1]][0])


def test_exact_recall_rates_role_reversal_and_accuracy():
    y = np.array([0,0,0,0,1,1])
    p = np.array([0,0,0,1,0,1])
    z = np.eye(2)[p]
    m = run.metrics(y,z,0)
    assert m["accuracy"] == pytest.approx(100*4/6)
    assert m["balanced_accuracy"] == 62.5
    assert m["majority_recall"] == 75.
    assert m["minority_recall"] == 50.
    assert m["predicted_minority_rate"] == pytest.approx(100*2/6)
    r = run.metrics(y,z,1)
    assert r["majority_recall"] == 50.
    assert r["minority_recall"] == 75.
    assert r["predicted_minority_rate"] == pytest.approx(100*4/6)
    assert all(run.metrics(y,z)[k] is None for k in run.ROLE)


def test_exact_hierarchical_aggregation_paired_ci_and_signs():
    rows = []
    for u in range(9):
        for seed in run.SEEDS:
            for direction in (0,1):
                value = float(u+seed-666+direction*4)
                rows.append(dict(dataset="D",teacher="T",method="centered_teacher_sfkd",ratio="70:30",
                    subject=u,seed=seed,majority=direction,draw=0,metrics={m:value for m in run.METRICS}))
    group = next(iter(run.aggregate(rows,"B").values()))
    assert [s["accuracy"] for s in group["subjects"]] == list(np.arange(9)+3.)
    assert group["mean"]["accuracy"] == 7.
    ref = copy.deepcopy(group)
    for u in range(9):
        for m in run.METRICS:
            ref["subjects"][u][m] = group["subjects"][u][m] - (u-4)
    c = run.contrast(group,ref,"test")["metrics"]["accuracy"]
    assert c["mean"] == 0.
    assert (c["positive"],c["zero"],c["negative"],c["df"]) == (4,1,4,8)
    half = 2.306004135204166 * np.std(np.arange(-4,5),ddof=1)/3
    assert c["ci95_low"] == pytest.approx(-half)
    assert c["ci95_high"] == pytest.approx(half)
    assert run.paired_ci([1e-14]*9)["zero"] == 9
    assert run.paired_ci([2.]*9)["ci95_low"] == 2.
    with pytest.raises(ValueError): run.aggregate(rows[:-1],"B")
    with pytest.raises(ValueError): run.aggregate(rows+rows[:1],"B")
    with pytest.raises(ValueError): run.paired_ci([1.]*8)


def test_gpu_eligibility_and_isolated_output_guards():
    assert run.idle(dict(utilization=0,free_mib=8192,compute_process_present=False))
    for key,value in (("utilization",1),("free_mib",8191),("compute_process_present",True)):
        v = dict(utilization=0,free_mib=8192,compute_process_present=False); v[key]=value
        assert not run.idle(v)
    with pytest.raises(ValueError): run.output_path(run.OUT.parent / "other.json")
    with pytest.raises(ValueError): run.output_path(run.REPORT.parent / "other.json", True)

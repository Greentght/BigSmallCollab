"""Independent teacher fine-tuning and student CE."""

from torch.nn import functional as F

from .native_core import Features, Native
from .registry import MI, file_sha, require


def kl(student, teacher, temp):
    return (
        F.kl_div(
            (student / temp).log_softmax(1),
            (teacher.detach() / temp).softmax(1),
            reduction="none",
        ).sum(1)
        * temp**2
    )


def run(t):
    results = {}
    for name in t.names:
        n = Native(t, name)
        for ep in range(1, n.epochs + 1):
            n.epoch(ep, None)
        teacher = t.method == "teacher_ft" and n.epochs == 10
        fresh_student = t.method == "student_ce" and "fresh_group" in t.trace
        if t.d in MI and (teacher or fresh_student):
            # Expose the frozen native head input and scores after the final update.
            tap = Features(n)
            try:
                train_z, train_h = n.scores(n.train, tap.take)
                test_z, test_h = n.scores(n.test, tap.take)
            finally:
                tap.close()
            t.ce_export = dict(
                train_h=train_h, train_logits=train_z, test_h=test_h, test_logits=test_z
            )
            results[name] = test_z
        else:
            results[name] = n.scores(n.test)[0]
    return results


def save_export(task, folder):
    import numpy as np

    arrays = {k: v.detach().cpu().numpy() for k, v in task.ce_export.items()}
    require(all(np.isfinite(a).all() for a in arrays.values()), "nonfinite CE export")
    for part, split, ids in (
        ("train", "cal", "calibration_uids"),
        ("test", "test", "test_uids"),
    ):
        y = np.asarray(task.split["y_" + split]).reshape(-1)
        arrays[part + "_uids"] = np.asarray(task.trace[ids], dtype=str)
        arrays[part + "_y"] = y
        require(
            arrays[part + "_logits"].shape == (len(y), task.classes)
            and arrays[part + "_h"].shape[0] == len(y) == len(arrays[part + "_uids"]),
            "inconsistent CE export",
        )
    path = folder / "ce_features.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)
    task.trace["ce_export_sha256"] = file_sha(path)

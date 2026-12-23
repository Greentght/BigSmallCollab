"""Strict identity checks for paired single- and four-window students."""
import numpy as np

def verify_pair(p, spec, frozen, teacher, student, target_sha):
    runs = [p.validate_run(p.run_folder(spec, student, arm, teacher), frozen, spec, student, arm, teacher)
            for arm in p.ARMS]
    if not all(runs):
        raise ValueError("Both paired arms must be complete")
    if any(r["teacher_target_cache_sha256"] != target_sha for r in runs):
        raise ValueError("Paired students did not use the same teacher target cache")
    for field in ("initial_model_sha256", "resolved_parameters", "resolved_module", "split_identity"):
        if runs[0][field] != runs[1][field]:
            raise ValueError("Paired student identity differs: " + field)
    paths = [p.run_folder(spec, student, arm, teacher) for arm in p.ARMS]
    proofs = [p.read(path/"input_tensor_audit.json") for path in paths]
    if proofs[0] != proofs[1] or proofs[0]["target_file_sha256"] != target_sha:
        raise ValueError("Independent raw tensor proofs disagree")
    with np.load(paths[0]/"predictions.npz") as a, np.load(paths[1]/"predictions.npz") as b:
        if not all(np.array_equal(a[k], b[k]) for k in ("uids","y")):
            raise ValueError("Paired trial identities differ")
    return dict(teacher=teacher, student=student, target_sha256=target_sha,
                frozen_sha256=p.digest(frozen), both_arms_verified=True)

def group_complete(p, spec, frozen):
    if not all(p.validate_run(p.run_folder(spec,m,a,t),frozen,spec,m,a,t) for m,a,t in p.records(spec)):
        return False
    for teacher in p.TEACHERS:
        for student in p.STUDENTS:
            paths = [p.run_folder(spec,student,a,teacher) for a in p.ARMS]
            if not all((path/"input_tensor_audit.json").exists() for path in paths):
                return False
            target_sha = p.read(paths[0]/"evaluation.json")["teacher_target_cache_sha256"]
            verify_pair(p,spec,frozen,teacher,student,target_sha)
    return True

def amendment(p, frozen, create=False):
    from pathlib import Path
    files = [Path(__file__), Path(__file__).with_name("run_p300_wcc_paired_v4.py"),
             Path(__file__).with_name("queue_p300_wcc_paired_v4.py")]
    record = dict(frozen_sha256=p.digest(frozen),
                  files={str(f.name): p.sha256(f) for f in files})
    path = p.ROOT/"audit_amendment_v4.json"
    if create and not path.exists():
        p.write(path, record)
    if not path.exists() or p.read(path) != record:
        raise ValueError("Audit amendment identity mismatch")

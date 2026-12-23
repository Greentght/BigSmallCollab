"""Independent paired experiment. Historical replay remains separately audited."""
from experiments.bidir import p300_wcc_balanced_protocol as p
from experiments.bidir import p300_ssvep_wcc_v4_protocol as old
from experiments.bidir import run_p300_wcc_balanced_engine as engine
from experiments.bidir.p300_wcc_balanced_audit import verify_pair, group_complete, amendment
import argparse, fcntl, hashlib, os
from pathlib import Path
import numpy as np
import torch

def tensor_hash(targets):
    h = hashlib.sha256()
    for key in ("trial", "maps"):
        x = targets[key].contiguous()
        h.update(key.encode())
        h.update(str((tuple(x.shape), x.dtype)).encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=p.DATASETS, required=True)
    ap.add_argument("--subject", type=int, required=True)
    ap.add_argument("--seed", type=int, choices=p.SEEDS, required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--folder")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    spec = dict(dataset=args.dataset, subject=args.subject, seed=args.seed)
    out = p.group_folder(spec)
    if args.folder and Path(args.folder).resolve() != out:
        raise ValueError("Reservation mismatch")
    out.mkdir(parents=True, exist_ok=True)
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = p.read(p.ROOT/"frozen.json")
        amendment(p, frozen)
        p.verify_frozen(frozen)
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        if torch.__version__ != "2.1.0+cu118" or os.getpriority(os.PRIO_PROCESS, 0) < 10:
            raise RuntimeError("Environment mismatch")
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        source, split = p.load_split(spec, frozen["parameters"])
        key = f"{args.dataset}:{args.subject}"
        expected = frozen["splits"][key]
        if source.manifest_sha256 != frozen["sources"][args.dataset]["manifest_sha256"] or p.digest(split["uids_cal"]) != expected["cal_uid_sha256"] or p.digest(split["uids_test"]) != expected["test_uid_sha256"]:
            raise ValueError("Source or split mismatch")
        if args.smoke:
            return engine.smoke(spec, frozen, split, device)
        ref = old.read(old.ROOT/"frozen.json")
        if expected != ref["splits"][key] or source.manifest_sha256 != ref["sources"][args.dataset]["manifest_sha256"]:
            raise ValueError("Historical baseline source mismatch")
        for student in p.STUDENTS:
            if not old.validate_run(old.run_folder(spec, student, "student_ce"), ref, spec, student, "student_ce"):
                raise ValueError("Missing matched baseline")
        for teacher in p.TEACHERS:
            complete = all(p.validate_run(p.run_folder(spec, s, a, teacher), frozen, spec, s, a, teacher)
                           for s in p.STUDENTS for a in p.ARMS)
            if complete:
                for student in p.STUDENTS:
                    target_sha = p.read(p.run_folder(spec, student, p.ARMS[0], teacher)/"evaluation.json")["teacher_target_cache_sha256"]
                    verify_pair(p, spec, frozen, teacher, student, target_sha)
                continue
            engine.train(spec, teacher, "teacher_ce", frozen, split, device)
            old_t = old.validate_run(old.run_folder(spec, teacher, "teacher_ce"), ref, spec, teacher, "teacher_ce")
            new_t = p.validate_run(p.run_folder(spec, teacher, "teacher_ce"), frozen, spec, teacher, "teacher_ce")
            if not old_t or old_t["initial_model_sha256"] != new_t["initial_model_sha256"] or old_t["resolved_parameters"] != new_t["resolved_parameters"]:
                raise ValueError("Teacher recipe mismatch")
            with np.load(old.run_folder(spec, teacher, "teacher_ce")/"predictions.npz") as a, np.load(p.run_folder(spec, teacher, "teacher_ce")/"predictions.npz") as b:
                if not all(np.array_equal(a[k],b[k]) for k in ("uids","y")):
                    raise ValueError("Teacher trial mismatch")
                audit = dict(historical_strict_match=bool(np.array_equal(a["logits"],b["logits"])),
                             max_abs_logit_diff=float(np.max(np.abs(a["logits"]-b["logits"]))),
                             differing_predictions=int(np.count_nonzero(a["prediction"] != b["prediction"])))
            p.write(p.run_folder(spec, teacher, "teacher_ce")/"replay_audit.json", audit)
            for student in p.STUDENTS:
                hashes = []
                for arm in p.ARMS:
                    targets = engine.load_targets(spec, teacher, frozen)
                    raw_hash = tensor_hash(targets)
                    hashes.append(raw_hash)
                    if raw_hash != hashes[0]:
                        raise ValueError("Raw teacher tensors differ between arms")
                    engine.train(spec, student, arm, frozen, split, device, teacher, targets)
                    if tensor_hash(targets) != raw_hash:
                        raise ValueError("Teacher targets mutated during training")
                    p.write(p.run_folder(spec, student, arm, teacher)/"input_tensor_audit.json",
                            dict(raw_tensor_sha256=raw_hash, target_file_sha256=p.read(engine.target_path(spec,teacher).with_suffix(".json"))["sha256"]))
                    del targets
                proof = verify_pair(p, spec, frozen, teacher, student,
                                    p.read(engine.target_path(spec,teacher).with_suffix(".json"))["sha256"])
                p.write(p.group_folder(spec)/teacher/student/"paired_audit.json",
                        dict(**proof, raw_tensor_sha256=hashes[0]))
        if not group_complete(p, spec, frozen):
            raise ValueError("Incomplete group")
        p.write(out/"group_completion.json",dict(spec=spec,frozen_sha256=p.digest(frozen),trainings=10))
        for teacher in p.TEACHERS:
            for suffix in (".npz",".json"):
                engine.target_path(spec,teacher).with_suffix(suffix).unlink(missing_ok=True)

if __name__ == "__main__":
    main()

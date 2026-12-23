import hashlib
from pathlib import Path
import numpy as np
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import all45_nocam_vs_kd_protocol as p
from experiments.bidir import wcc_final_protocol as w
from experiments.bidir import run_wcc_csp_im_v1 as r

frozen = w.read(w.ROOT / "frozen.json")
spec = w.job("neurogpt_ifnet", "AlexMI", subject=0, seed=666)
ref = frozen["references"][w.ref_key("neurogpt_ifnet", "AlexMI", 0, 666)]["ce"]["neurogpt"]
assert f.sha(ref["path"]) == ref["evaluation_sha256"]
assert f.sha(Path(ref["path"]).with_name("predictions.npz")) == ref["predictions_sha256"]
pred = w.prediction(ref["path"], "neurogpt")
idx = w.read(r.REF)
key = "neurogpt_ifnet/AlexMI/s0_seed666"
old = idx[key]
assert f.sha(old["origin_path"]) == old["evaluation_sha256"]
source, split, train_uid, test_uid = f.data_for("AlexMI", 0, 666, frozen["protocol"])
assert f.uid_hash(train_uid) == "1e40ca6f892acd672be8fce1576184814eff37367ad5354f52a6b6909de8dd2e"
assert f.uid_hash(test_uid) == "ce9f10af8eb253561c62b8cc89ddbb49507351a0d787700baca05f6c5edca8ff"
cp = r.CSP / "AlexMI/s0_z666.npz"
with np.load(cp, allow_pickle=False) as z:
    assert np.array_equal(z["uid"], np.asarray(train_uid, dtype=str))
    assert np.array_equal(z["y"], split["y_cal"])
print("PASS", source.source_manifest_sha256, pred[2].shape, cp, f.sha(cp))

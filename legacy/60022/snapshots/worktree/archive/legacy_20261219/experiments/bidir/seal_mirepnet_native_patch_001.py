import os,json,hashlib
from pathlib import Path
root=Path("/data1/llx/BigSmallcollab/results/bidir/mi_evidence_interventions_001_3seed_v1")
src=root/"input_revisions"/"s2_seed666_mirepnet_native_v1"
dst=root/"patches"/"mirepnet_s2_seed666"/"inputs"
assert src.is_dir() and not dst.exists()
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
rev=json.loads((src/"revision_manifest.json").read_text())
old=json.loads((root/"inputs/folds/s2_seed666/fold_manifest.json").read_text())
assert rev["status"]=="PASS" and sha(src/"mirepnet.npz")==rev["input_sha256"]
for n,h in rev["metadata_sha256"].items():assert sha(src/n)==h
fm=dict(old)
fm.update(models=["mirepnet"],files_sha256={"mirepnet":rev["input_sha256"]},
  file_shapes={"mirepnet":old["file_shapes"]["mirepnet"]},
  preprocessing_config_sha256={"mirepnet":old["preprocessing_config_sha256"]["mirepnet"]},
  EA_sha256=rev["native_ea_sha256"],main_meta_rows=784,matched_meta_rows=392,zero_audit_rows=392,
  dose_meta_sha256=rev["metadata_sha256"]["dose_meta.csv"],
  matched_dose_meta_sha256=rev["metadata_sha256"]["matched_dose_meta.csv"],
  zero_path_audit_sha256=rev["metadata_sha256"]["zero_path_audit.csv"],
  revision="native_mirepnet_numeric_environment_v1",native_versions=rev["native_versions"],
  original_input_sha256=rev["original_input_sha256"],source_hashes_unchanged=True)
(src/"fold_manifest.json").write_text(json.dumps(fm,indent=2,sort_keys=True)+"\n")
dst.parent.mkdir(parents=True,exist_ok=True)
os.rename(src,dst)
print("PATCH_SEALED",dst,rev["input_sha256"],sha(dst/"fold_manifest.json"),flush=True)

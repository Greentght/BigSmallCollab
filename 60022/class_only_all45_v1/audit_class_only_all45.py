import json, pathlib, hashlib, collections
root=pathlib.Path("/data1/llx/BigSmallcollab/results/bidir")
g=root/"class_only_all45_v1/runs"; f=root/"csp_all45_v1/runs"
counts=collections.Counter(); errors=[]; matched=0; parity=0; total=0
for file in g.glob("*/*/*/G/result.json"):
    a=json.loads(file.read_text());j=a["job"];total+=1
    counts[(j["big"],j["small"])]+=1
    npz=file.with_suffix(".npz")
    h=hashlib.sha256()
    with npz.open("rb") as fh:
        for block in iter(lambda:fh.read(1048576),b""): h.update(block)
    if h.hexdigest()!=a["sha256"]: errors.append(str(file)+":sha")
    for trace in a["initial"].values():
        for item in trace.get("native_forward_parity",[]):
            if not item["exact_logits"]: errors.append(str(file)+":parity")
            parity+=1
    ref=f/j["ds"]/(j["big"]+"_"+j["small"])/("s%d_z%d"%(j["s"],j["z"]))/"F/result.json"
    if ref.exists():
        b=json.loads(ref.read_text())
        for k in ("initial","train_uid_sha256","test_uid_sha256","epochs","exposures"):
            if a[k]!=b[k]: errors.append(str(file)+":"+k)
        matched+=1
print(json.dumps(dict(total=total,matched_F=matched,native_parity_batches=parity,counts={"/".join(k):v for k,v in counts.items()},errors=errors[:20],error_count=len(errors)),sort_keys=True),flush=True)

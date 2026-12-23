from pathlib import Path
import hashlib
import json
import os

from experiments.bidir import wcc_final_protocol as w
from experiments.bidir import run_wcc_csp_im_v1 as r
from experiments.storage import external_path

excluded = {315, 336, 351, 375, 399}
groups = w.all_teacher_groups()
assert len(groups) == 423
frozen = w.read(w.ROOT / "frozen.json")
ref_index = w.read(r.REF)
expected = {}

def add(old, sha, kind):
    old = str(old)
    if old in expected:
        assert expected[old]["sha256"] == sha, (old,expected[old],sha)
        expected[old]["kinds"].add(kind)
    else:
        expected[old]={"old_path":old,"sha256":sha,"kinds":{kind}}

formal_indices = [i for i in range(315,423) if i not in excluded]
crosscheck_indices = [399]
for i in formal_indices + crosscheck_indices:
    g=groups[i]
    t,ds,sub,seed=g["teacher"],g["dataset"],g["subject"],g["seed"]
    for student in w.STUDENTS:
        pair=t+"_"+student
        key=w.ref_key(pair,ds,sub,seed)
        entry=frozen["references"][key]["ce"][student]
        add(entry["path"],entry["evaluation_sha256"],"current-evaluation")
        add(str(Path(entry["path"]).with_name("predictions.npz")),entry["predictions_sha256"],"current-predictions")
        old=ref_index[f"{pair}/{ds}/s{sub}_seed{seed}"]
        add(old["origin_path"],old["evaluation_sha256"],"historical-evaluation")
    first=w.STUDENTS[0]
    key=w.ref_key(t+"_"+first,ds,sub,seed)
    trec=frozen["references"][key]["ce"][t]
    add(trec["path"],trec["evaluation_sha256"],"teacher-current-evaluation")
    add(str(Path(trec["path"]).with_name("predictions.npz")),trec["predictions_sha256"],"teacher-current-predictions")
    csp=r.CSP/ds/f"s{sub}_z{seed}.npz"
    expected[str(csp)]={"old_path":str(csp),"sha256":None,"kinds":{"csp-npz"}}
    expected[str(csp.with_suffix(".json"))]={"old_path":str(csp.with_suffix(".json")),"sha256":None,"kinds":{"csp-sidecar"}}

rows=[]
for old,rec in expected.items():
    local=external_path(old)
    exists=local.is_file()
    digest=hashlib.sha256(local.read_bytes()).hexdigest() if exists else None
    rows.append(dict(old_path=old,local_path=str(local),expected_sha256=rec["sha256"],kinds=sorted(rec["kinds"]),exists=exists,actual_sha256=digest,ok=exists and (rec["sha256"] is None or digest==rec["sha256"])))
missing=[x for x in rows if not x["exists"]]
mismatch=[x for x in rows if x["exists"] and not x["ok"]]
out=Path("/data/llx/BigSmallcollab/results/bidir/wcc_csp_im_7002_xcheck_v1/tail_input_inventory.json")
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(dict(indices=formal_indices,excluded=sorted(excluded),group_count=103,crosscheck_support_only=crosscheck_indices,rows=rows,missing=missing,mismatch=mismatch),indent=2)+"\n")
print(json.dumps({"formal_groups":103,"crosscheck_support_only":crosscheck_indices,"files_expected":len(rows),"exists_ok":sum(x["ok"] for x in rows),"missing":len(missing),"mismatch":len(mismatch),"missing_kinds":{k:sum(k in x["kinds"] for x in missing) for k in ("current-evaluation","current-predictions","historical-evaluation","teacher-current-evaluation","teacher-current-predictions","csp-npz","csp-sidecar")},"output":str(out)},indent=2))

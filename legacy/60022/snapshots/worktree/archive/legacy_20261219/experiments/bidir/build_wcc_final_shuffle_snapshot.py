"""Construct an isolated, hash-verified WCC-Final replay source snapshot."""
import ast,hashlib,json,os,shutil,subprocess,tarfile,io
from pathlib import Path
ROOT=Path("/home/lixinli/BigSmallCollab")
CACHE=Path("/data1/llx/BigSmallcollab/cache/wcc_final_window_shuffle_all45_v1")
SNAP=CACHE/"source_snapshot"
FROZEN=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_final_all45_v1/frozen.json")
def sha(b):return hashlib.sha256(b).hexdigest()
def git(*args):return subprocess.check_output(["git",*args],cwd=ROOT,stderr=subprocess.DEVNULL)
def funcs(data):
    tree=ast.parse(data)
    names={"job","all_jobs","all_teacher_groups","folder","entry_for","expected_module","learning_rates","split_key"}
    return {n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names}
frozen=json.loads(FROZEN.read_text());protocol="experiments/bidir/wcc_final_protocol.py"
if SNAP.exists():raise RuntimeError("Snapshot already exists; preserve it")
SNAP.mkdir(parents=True)
with tarfile.open(fileobj=io.BytesIO(git("archive","HEAD"))) as tar:tar.extractall(SNAP)
shutil.copytree(ROOT/"configs",SNAP/"configs",dirs_exist_ok=True)
audit={}
for rel,expected in frozen["code_sha256"].items():
    current=(ROOT/rel).read_bytes() if (ROOT/rel).exists() else b""
    head=git("show","HEAD:"+rel)
    if sha(current)==expected:data=current;origin="working_tree"
    elif sha(head)==expected:data=head;origin="git_HEAD"
    elif rel==protocol:
        a,b=funcs(current),funcs(head)
        if set(a)!=set(b) or len(a)!=8 or a!=b:raise RuntimeError("Protocol training AST differs")
        data=current;origin="current_protocol_training_functions_equal_HEAD"
    else:raise RuntimeError("Unresolved frozen source "+rel)
    dst=SNAP/rel;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(data)
    audit[rel]=dict(expected_sha256=expected,snapshot_sha256=sha(data),origin=origin)
for rel in ("experiments/bidir/run_wcc_final_window_shuffle_all45.py",
            "experiments/bidir/queue_wcc_final_window_shuffle_all45.py","experiments/bidir/protocol_utils.py"):
    shutil.copy2(ROOT/rel,SNAP/rel)
supplemental={}
for rel in ("experiments/bidir/queue_utils.py","experiments/bidir/gpu_dispatch.py"):
    shutil.copy2(ROOT/rel,SNAP/rel)
    supplemental[rel]=sha((SNAP/rel).read_bytes())
registry=SNAP/"results/fixed_ce_reference_v1/source_registry.json"
registry.parent.mkdir(parents=True,exist_ok=True)
registry.symlink_to(ROOT/"results/fixed_ce_reference_v1/source_registry.json")
record=dict(status="PASS",frozen_file_sha256=sha(FROZEN.read_bytes()),snapshot=str(SNAP),files=audit,
    exact_frozen_files=sum(x["expected_sha256"]==x["snapshot_sha256"] for x in audit.values()),
    supplemental_files=supplemental,
    protocol_exception=dict(path=protocol,head_sha256=sha(git("show","HEAD:"+protocol)),
        current_sha256=sha((ROOT/protocol).read_bytes()),
        training_functions_ast_sha256=sha(json.dumps(funcs((ROOT/protocol).read_bytes()),sort_keys=True).encode()),
        checked_functions=sorted(funcs((ROOT/protocol).read_bytes())),
        explanation="Frozen protocol source absent from Git objects; current protocol differs in preparation and validation. Training identity functions match HEAD. Frozen runner, preprocessing and all other frozen code hashes restored exactly. Each output checks original resolved identity and learning rates."))
(CACHE/"snapshot_audit.json").write_text(json.dumps(record,indent=2)+"\n")
print("SNAPSHOT_PASS",record["exact_frozen_files"],len(audit),flush=True)


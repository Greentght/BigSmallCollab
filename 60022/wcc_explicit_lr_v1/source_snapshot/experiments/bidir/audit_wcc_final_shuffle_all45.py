"""Independent paired audit of existing WCC-Final and window-shuffle predictions."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMBA_NUM_THREADS","BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse,csv,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
import torch
# Compatibility for the already queued read-only shuffle audit.
from experiments.storage import PROJECT_ROOT
import experiments.bidir, experiments.finetune, experiments.distill, collab
for package in (experiments.bidir, experiments.finetune, experiments.distill, collab):
    package.__path__.append(str(PROJECT_ROOT / "archive/legacy_20261219" / package.__name__.replace(".", "/")))
from experiments.bidir import wcc_final_protocol as p, fixed_fewshot as f
from experiments.bidir.wcc_five_arm_001 import window_derangements as original_derangements
from experiments.storage import require_report_output
ROOT=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_final_window_shuffle_all45_v1")
REPORT=require_report_output("wcc_final_shuffle_all45_100_v1/summary.csv").parent
BASE=p.REPORT/"summary.json"
FROZEN=p.ROOT/"frozen.json"
SNAPBASE=Path("/data1/llx/BigSmallcollab/cache/wcc_final_window_shuffle_all45_v1")
SNAP=SNAPBASE/"source_snapshot"
SEEDS=(666,667,668)
POSSIBLE=[v for v in itertools.permutations(range(4)) if all(v[i]!=i for i in range(4))]
def check(v,msg):
    if not v:raise ValueError(msg)
def read(pth):return json.loads(Path(pth).read_text())
def sha(pth):
    h=hashlib.sha256()
    with Path(pth).open("rb") as stream:
        for b in iter(lambda:stream.read(1048576),b""):h.update(b)
    return h.hexdigest()
def write_json(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n");os.replace(tmp,path)
def write_csv(path,rows):
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",newline="",encoding="utf-8-sig") as s:
        w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,path)
def metric(y,pred):
    check(y.shape==pred.shape and y.ndim==1 and len(y)>0,"prediction shape")
    return dict(accuracy=float(np.mean(y==pred)*100),balanced_accuracy=float(np.mean([np.mean(pred[y==c]==c) for c in np.unique(y)])*100))
def newpath(pair,ds,s,z):
    return ROOT/"runs"/pair/ds/"wcc_final_window_shuffle"/f"s{s}_seed{z}"
def permutation(uids,seed):
    out=[]
    for uid in uids:
        digest=hashlib.sha256((str(seed)+"\0"+uid+"\0C_shuffled").encode()).digest()
        out.append(POSSIBLE[int.from_bytes(digest[:8],"big")%len(POSSIBLE)])
    return np.asarray(out,dtype=np.int64)
def audit_one(spec,origin,frozen,require_new):
    pair,ds,s,z=(spec[k] for k in ("pair","dataset","subject","seed"))
    teacher,student=pair.split("_")
    oldpath=Path(origin["origin_path"]);old=read(oldpath)
    check(sha(oldpath)==origin["evaluation_sha256"] and sha(oldpath.with_name("predictions.npz"))==origin["predictions_sha256"],"original provenance SHA")
    check(old["epochs"]==100 and old["dataset"]==ds and old["subject"]==s and old["seed"]==z and old["pair"]==pair,"original job identity")
    refs=frozen["references"][p.ref_key(pair,ds,s,z)]["ce"]
    oi=old["identity"];expected=p.expected_module(frozen,spec);rates=p.learning_rates(frozen,spec)
    check(oi["protocol"]==frozen["protocol"],"original protocol")
    if origin["origin_version"]=="WCC-Final":
        check(old["module"]==expected,"original module")
    else:
        p.check_reuse_module(old["module"],expected,student,origin["origin_version"],rates["n_cal"],float(refs[student]["parameters"]["lr"]))
    for k in ("effective_head_lr","effective_probe_lr"):
        check(abs(float(origin["actual_"+k])-float(rates[k]))<1e-12,"original effective LR "+k)
    for m in (teacher,student):
        ref=refs[m]
        check(oi["parameters"][m]==ref["parameters"],"original native recipe "+m)
        p.validate_initial_trace(oi["initial"][m],m,ref)
        for k in ("source_manifest_sha256","train_uid_sha256","test_uid_sha256"):
            check(oi[k]==ref["identity"][k],"original source split "+k)
    with np.load(oldpath.with_name("predictions.npz"),allow_pickle=False) as a:
        old_u=a["uids"].astype(str);old_y=a["y"].copy()
        old_teacher=a[teacher].copy();old_main=a[student].copy();old_aux=a[student+"_aux"].copy();old_fold=a[student+"_folded"].copy()
        check(np.array_equal(old_fold,a[student+"_avg_head"]),"original folding predictions")
    for arr,head in ((old_main,None),(old_aux,"aux"),(old_fold,"folded")):
        measured=metric(old_y,arr)
        target=old["models"][student] if head is None else old["models"][student][head]
        check(measured=={k:target[k] for k in measured},"original metric "+str(head))
    if not require_new:return None
    d=newpath(pair,ds,s,z);marker=read(d/"completion.json")
    names={"evaluation_sha256":"evaluation.json","predictions_sha256":"predictions.npz",
           "identity_sha256":"resolved_identity.json","permutation_sha256":"shuffle_permutation.json","training_sha256":"training.json"}
    check(marker["job"]==spec and all(marker[k]==sha(d/v) for k,v in names.items()),"shuffle sealed hashes")
    doc=read(d/"evaluation.json");ident=doc["identity"];perm=read(d/"shuffle_permutation.json")
    check(doc["job"]==spec and doc["epochs"]==100 and doc["evaluation_scope"]=="test" and doc["module"]==expected,"shuffle recipe")
    check(ident==read(d/"resolved_identity.json"),"resolved identity")
    check(ident["experiment_arm"]=="wcc_final_window_shuffle" and ident["original_frozen_sha256"]==p.frozen_hash(frozen)
          and ident["original_runner_sha256"]==sha(SNAP/"experiments/bidir/run_wcc_final.py"),"shuffle source runner")
    check(ident["module"]==expected and ident["protocol"]==oi["protocol"],"shuffle protocol")
    evidence=ident["original_comparison"]
    check(evidence["origin_path"]==str(oldpath) and evidence["evaluation_sha256"]==origin["evaluation_sha256"]
          and evidence["origin_version"]==origin["origin_version"]
          and evidence["actual_module"]==old["module"]
          and evidence["original_source_manifest_sha256"]==oi["source_manifest_sha256"],"original comparison evidence")
    check(ident["runner_sha256"]==sha(SNAP/"experiments/bidir/run_wcc_final_window_shuffle_all45.py"),"shuffle runner")
    check(all(ident["thread_environment"].get(k)=="1" for k in p.THREAD_KEYS),"thread environment")
    for k in ("source_manifest_sha256","train_uid_sha256","test_uid_sha256","parameters"):
        check(ident[k]==oi[k],"paired identity "+k)
    for k in rates:check(ident[k]==rates[k] and doc[k]==rates[k],"resolved rate "+k)
    check((ident["CPU_threads"],ident["interop_threads"],ident["dataloader_workers"])==(1,1,0)
          and ident["effective_nice"]>=10 and ident["environment"]==dict(torch="2.1.0+cu118",cuda="11.8"),"resources")
    for m in (teacher,student):
        p.validate_initial_trace(ident["initial"][m],m,refs[m])
        check(ident["initial"][m]["initial_model_sha256"]==oi["initial"][m]["initial_model_sha256"],"paired initialization "+m)
        if m=="mirepnet":check(ident["preprocessing"][m]["ea_sha256"]==oi["preprocessing"][m]["ea_sha256"],"MI EA")
    check(perm["seed"]==z and f.uid_hash(perm["train_uids"])==ident["train_uid_sha256"]
          and len(perm["train_uids"])==rates["n_cal"],"permutation UID")
    generator=torch.Generator(device="cpu").manual_seed(z+int(frozen["protocol"]["shuffle_seed_offset"]))
    orders=torch.stack([torch.randperm(rates["n_cal"],generator=generator) for _ in range(100)]).numpy()
    check(f.array_sha(orders)==ident["training_order_sha256"],"training order")
    expected_perm=permutation(perm["train_uids"],z)
    check(np.array_equal(expected_perm,original_derangements(perm["train_uids"],z)),
          "original five-arm derangement differs")
    check(np.array_equal(expected_perm,np.asarray(perm["permutation"])) and
          f.array_sha(expected_perm)==perm["permutation_sha256"]==ident["shuffle_permutation_sha256"],"permutation")
    check(len(ident["teacher_target_sha256"])==100 and all(len(x)==64 for x in ident["teacher_target_sha256"]),"teacher target epochs")
    check([r["epoch"] for r in read(d/"training.json")["history"]]==list(range(1,101)),"training epochs")
    r=doc["reparameterization"]
    check(r["differing_predictions"]==r["extra_parameters"]==r["extra_inference_flops"]==0 and
          r["max_abs_logit_diff"]<1e-4 and r["native_parameters"]==r["folded_parameters"],"folding")
    with np.load(d/"predictions.npz",allow_pickle=False) as b:
        check(np.array_equal(old_u,b["uids"].astype(str)) and np.array_equal(old_y,b["y"]) and
              np.array_equal(old_teacher,b[teacher]),"paired test order or teacher")
        check(np.array_equal(b[student+"_folded"],b[student+"_avg_head"]),"shuffle folded predictions")
        scores={}
        for name,key in (("main",student),("aux",student+"_aux"),("folded",student+"_folded")):
            measured=metric(old_y,b[key]);target=doc["models"][student] if name=="main" else doc["models"][student][name]
            check(measured=={k:target[k] for k in measured},"shuffle metric "+name)
            scores[name]=measured["accuracy"]
    base_acc=metric(old_y,old_fold)["accuracy"]
    return dict(teacher=teacher,student=student,dataset=ds,subject=s,seed=z,
          shuffle_folded=scores["folded"],wcc_folded=base_acc,delta_pp=scores["folded"]-base_acc,
          shuffle_main=scores["main"],shuffle_aux=scores["aux"],wcc_main=metric(old_y,old_main)["accuracy"],
          wcc_aux=metric(old_y,old_aux)["accuracy"],origin_version=origin["origin_version"],
          wcc_path=str(oldpath),wcc_evaluation_sha256=origin["evaluation_sha256"],
          wcc_predictions_sha256=origin["predictions_sha256"],shuffle_path=str(d),
          shuffle_evaluation_sha256=marker["evaluation_sha256"],shuffle_predictions_sha256=marker["predictions_sha256"],
          permutation_sha256=ident["shuffle_permutation_sha256"],teacher_targets_sha256=f.digest(ident["teacher_target_sha256"]),
          n_cal=rates["n_cal"],effective_head_lr=rates["effective_head_lr"],effective_probe_lr=rates["effective_probe_lr"])
def verify_snapshot():
    import ast,subprocess
    snap=read(SNAPBASE/"snapshot_audit.json")
    check(snap["status"]=="PASS" and snap["snapshot"]==str(SNAP) and snap["frozen_file_sha256"]==sha(FROZEN),"snapshot provenance")
    for k,v in snap["files"].items():
        check(sha(SNAP/k)==v["snapshot_sha256"],"snapshot file "+k)
        if k!=snap["protocol_exception"]["path"]:
            check(v["snapshot_sha256"]==v["expected_sha256"],"frozen source "+k)
        else:check(v["snapshot_sha256"]==snap["protocol_exception"]["current_sha256"],"protocol exception")
    for k,h in snap["supplemental_files"].items():check(sha(SNAP/k)==h,"snapshot supplement "+k)
    five_manifest=Path("/data1/llx/BigSmallcollab/results/bidir/wcc_five_arm_001_9pair_3seed_v1/manifest.json")
    five_source=f.ROOT/"experiments/bidir/wcc_five_arm_001.py"
    check(sha(five_source)==read(five_manifest)["code_sha256"]["experiments/bidir/wcc_five_arm_001.py"],
          "original five-arm source hash")
    exc=snap["protocol_exception"]
    head=subprocess.check_output(["git","show","753f86be737611cbd443e1321f18148e8889970d:"+exc["path"]],cwd=f.ROOT)
    check(hashlib.sha256(head).hexdigest()==exc["head_sha256"],"protocol HEAD evidence")
    current=(SNAP/exc["path"]).read_text()
    def funcs(source):
        return {node.name:ast.dump(node,include_attributes=False) for node in ast.parse(source).body
                if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))}
    a,b=funcs(head.decode()),funcs(current)
    for name in exc["checked_functions"]:check(a[name]==b[name],"protocol semantic difference "+name)
    return snap
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--baseline-only",action="store_true");ap.add_argument("--sample",type=int,default=0);ap.add_argument("--snapshot-only",action="store_true");args=ap.parse_args()
    if args.snapshot_only:
        snap=verify_snapshot();print("SNAPSHOT_PASS",len(snap["files"]),flush=True);return
    frozen=read(FROZEN);base=read(BASE)
    check(base["complete_cells"]==45 and base["completed_runs"]==1269,"original completion")
    origins={(r["job"]["pair"],r["job"]["dataset"],r["job"]["subject"],r["job"]["seed"]):r for r in base["provenance"]}
    check(len(origins)==1269,"original coverage")
    specs=p.all_jobs();check(len(specs)==1269,"expected jobs")
    if not args.baseline_only and not args.sample:
        complete=read(ROOT/"completion.json");manifest=read(ROOT/"manifest.json")
        check(complete["status"]=="PASS" and complete["groups"]==423 and complete["cells"]==45
              and complete["runs"]==1269 and complete["seeds"]==list(SEEDS)
              and complete["manifest_sha256"]==sha(ROOT/"manifest.json"),"global training completion")
        check(manifest["original_frozen_file_sha256"]==sha(FROZEN)
              and manifest["original_summary_sha256"]==sha(BASE)
              and manifest["reference_index_sha256"]==sha(ROOT/"reference_index.json"),"training manifest provenance")
        snap=verify_snapshot()
        for k,h in manifest["code_sha256"].items():check(sha(SNAP/k)==h,"frozen runtime code "+k)
        check(len(complete["completions"])==1269,"global completion coverage")
        for spec in specs:
            key=f'{spec["pair"]}/{spec["dataset"]}/s{spec["subject"]}_seed{spec["seed"]}'
            check(complete["completions"][key]==sha(newpath(spec["pair"],spec["dataset"],spec["subject"],spec["seed"])/"completion.json"),"global completion hash")
    rows=[];checked=0;groups={}
    for spec in specs:
        key=tuple(spec[k] for k in ("pair","dataset","subject","seed"))
        check(key in origins and origins[key]["available"],"missing original")
        path=newpath(*key)/"completion.json"
        use_new=not args.baseline_only and path.is_file()
        if not args.baseline_only and not args.sample:check(use_new,"missing shuffle "+str(key))
        result=audit_one(spec,origins[key],frozen,use_new)
        checked+=1
        if result:
            rows.append(result)
            group=(result["teacher"],result["dataset"],result["subject"],result["seed"])
            fingerprint=(result["permutation_sha256"],result["teacher_targets_sha256"])
            check(group not in groups or groups[group]==fingerprint,"teacher group target mismatch")
            groups[group]=fingerprint
        if args.sample and len(rows)>=args.sample:break
    if args.baseline_only or args.sample:
        print("PARTIAL_CHECK",dict(original_checked=checked,shuffle_checked=len(rows),formal_export=False),flush=True);return
    check(len(rows)==1269 and len(groups)==423,"shuffle coverage")
    cells=[]
    for pair,ds in p.CASES:
        teacher,student=pair.split("_");group=[r for r in rows if (r["teacher"],r["student"],r["dataset"])==(teacher,student,ds)]
        check(len(group)==p.DATASETS[ds]*3 and {(r["subject"],r["seed"]) for r in group}==
              {(s,z) for s in range(p.DATASETS[ds]) for z in SEEDS},"cell coverage")
        row=dict(teacher=teacher,student=student,dataset=ds)
        for metric_name in ("shuffle_folded","wcc_folded","delta_pp","shuffle_main","shuffle_aux"):
            row[metric_name]=float(np.mean([np.mean([r[metric_name] for r in group if r["seed"]==z]) for z in SEEDS]))
        row.update(completed_runs=len(group),expected_runs=p.DATASETS[ds]*3)
        for z in SEEDS:
            for metric_name in ("shuffle_folded","wcc_folded","delta_pp"):
                row[f"{metric_name}_{z}"]=float(np.mean([r[metric_name] for r in group if r["seed"]==z]))
        cells.append(row)
    check(len(cells)==45,"cell count")
    REPORT.mkdir(parents=True,exist_ok=True)
    check(not (REPORT/"completion.json").exists(),"refuse overwrite sealed report")
    write_csv(REPORT/"summary.csv",cells);write_csv(REPORT/"paired_runs.csv",rows)
    report=("# WCC-Final 同试次四窗打乱配对复核\n\n"
       "完成 45/45 单元、1269/1269 配对运行，423 个教师共享组。每个单元先在各种子内等权平均被试 Accuracy (%)，再等权平均 666、667、668。"
       "delta_pp 为打乱折叠准确率减 WCC 折叠准确率。\n\n"
       "复核原始来源 SHA、100 轮、原生参数、有效学习率、固定拆分、初始化、MIRepNet EA、置换映射、教师共享目标哈希、预测顺序与指标、零开销折叠。"
       "置换作用于同试次教师 logits，随后由相同损失计算概率和熵门控。\n\n"
       "训练使用独立源码快照，保留冻结文件哈希和协议验证例外记录，见 completion.json 的 snapshot_audit_sha256。"
       "原 WCC-Final 含经既有严格等价审计复用的 v1/v2/v4 历史结果；逐折来源记录于 paired_runs.csv。"
       "本复核仅读取既有预测和元数据。历史外测已被查看，不能视为全新盲测。\n")
    tmp=REPORT/"report.md.tmp";tmp.write_text(report);os.replace(tmp,REPORT/"report.md")
    manifest=dict(status="PASS",cells=45,runs=1269,expected_cells=45,expected_runs=1269,seeds=list(SEEDS),
      teacher_groups=423,summary_csv=str(REPORT/"summary.csv"),summary_sha256=sha(REPORT/"summary.csv"),
      paired_runs_csv=str(REPORT/"paired_runs.csv"),paired_runs_sha256=sha(REPORT/"paired_runs.csv"),
      report_sha256=sha(REPORT/"report.md"),original_summary_sha256=sha(BASE),original_frozen_sha256=sha(FROZEN),
      runtime_snapshot=str(SNAP),snapshot_audit_sha256=sha(SNAPBASE/"snapshot_audit.json"),
      aggregation="subject mean within seed, equal mean across three seeds",metric="Accuracy (%)",delta="Shuffle minus WCC (pp)",
      no_raw_test_access=True,no_training_or_inference=True)
    write_json(REPORT/"completion.json",manifest)
    print("FINAL_PASS",json.dumps(manifest,ensure_ascii=False),flush=True)
if __name__=="__main__":main()

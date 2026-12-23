"""Inventory local Python dependencies absent or different in the Git baseline."""
import ast,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OWN={
"wcc_linear_grid_outer.py","queue_wcc_linear_grid_outer.py","wcc_linear_grid_v4.py",
"queue_wcc_linear_grid_v4.py","wcc_linear_erp_mirepnet_v4.py","queue_wcc_linear_erp_mirepnet_v4.py",
"wcc_linear_grid_worker_fixed.py","queue_wcc_linear_grid_resume.py","supervise_wcc_linear_grid.py",
"supervise_wcc_linear_grid_resume.py","supervise_wcc_linear_erp.py","report_wcc_linear_grid.py",
"watch_wcc_linear_grid.py","cache_wcc_linear_erp_ce.py","audit_wcc_grid_reference.py",
"audit_wcc_grid_folds.py","inventory_wcc_linear_dependencies.py"}
def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)
def main():
    tree={}
    for line in git("ls-tree","-r","HEAD").decode().splitlines():
        meta,path=line.split("\t",1); tree[path]=meta.split()[2]
    pending=[ROOT/"experiments/bidir"/n for n in OWN]; seen=set(); deps=[]
    def add(module):
        if not module:return
        p=ROOT.joinpath(*module.split("."))
        for candidate in (p.with_suffix(".py"),p/"__init__.py"):
            if candidate.is_file() and candidate not in seen:pending.append(candidate)
    while pending:
        path=pending.pop()
        if path in seen or not path.is_file():continue
        seen.add(path); rel=str(path.relative_to(ROOT)); data=path.read_bytes()
        blob=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        if path.name not in OWN and tree.get(rel)!=blob:
            deps.append(dict(path=rel,sha256=hashlib.sha256(data).hexdigest(),
                git_baseline="absent" if rel not in tree else "different"))
        try: root=ast.parse(data,filename=rel)
        except (SyntaxError,UnicodeDecodeError):continue
        for node in ast.walk(root):
            if isinstance(node,ast.Import):
                for a in node.names:add(a.name)
            elif isinstance(node,ast.ImportFrom) and node.level==0 and node.module:
                add(node.module)
                for a in node.names:add(node.module+"."+a.name)
    out=ROOT/"docs/wcc_linear_grid_dependencies_v4.json"
    out.write_text(json.dumps(dict(note="静态 Python 导入可达的既有工作区文件。缺失或不同的基线文件需保留原工作区。动态导入及配置另见运行清单。",baseline=git("rev-parse","HEAD").decode().strip(),dependencies=sorted(deps,key=lambda r:r["path"])),ensure_ascii=False,indent=2)+"\n")
    print("inventoried",len(seen),"local modules,",len(deps),"baseline differences",out,flush=True)
if __name__=="__main__":main()


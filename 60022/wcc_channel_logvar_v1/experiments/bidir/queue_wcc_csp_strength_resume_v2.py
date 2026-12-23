"""Resume the original queue without replacing logs or completed results."""
import os
import subprocess
import sys
import uuid
from pathlib import Path
from experiments.bidir import queue_wcc_csp_strength_v1 as q


def launch(g,gpu,attempt,pilot):
    t,ds,s,z=(g[k] for k in ("teacher","dataset","subject","seed"))
    log=q.ROOT/"logs"/f"strength_v1_resume2_{t}_{ds}_s{s}_seed{z}_{uuid.uuid4().hex}.log"
    stream=log.open("x")
    cmd=["nice","-n","10",sys.executable,"-u","-B","-m","experiments.bidir.run_wcc_csp_strength_resume_v2",
         "--teacher",t,"--dataset",ds,"--subject",str(s),"--seed",str(z),"--gpu",str(gpu)]
    if pilot:cmd.append("--pilot")
    proc=subprocess.Popen(cmd,cwd=q.HERE,env=os.environ.copy(),stdin=subprocess.DEVNULL,
                          stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    return dict(proc=proc,stream=stream,gpu=gpu,attempt=attempt,log=str(log))


if __name__=="__main__":
    provenance=q.ROOT/"resume_v2_provenance.json"
    doc=dict(reason="fp32 mass guard exceeded 1e-6; independently verify affected batches in float64",
             unchanged_training_formula=True,guard=4e-6,float64_mass_guard=1e-12,
             code_sha256={str(Path(__file__).resolve()):q.sha(__file__),
                          str(q.HERE/"experiments/bidir/run_wcc_csp_strength_resume_v2.py"):q.sha(q.HERE/"experiments/bidir/run_wcc_csp_strength_resume_v2.py")})
    if provenance.exists():assert q.read(provenance)==doc
    else:q.write(provenance,doc)
    q.launch=launch
    q.main()

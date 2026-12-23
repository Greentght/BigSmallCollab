"""Export complete scale-grid datasets and final report."""
import os,time,subprocess
from pathlib import Path
from experiments.bidir import wcc_linear_scale_outer as p
COUNTS={"BNCI2014001":9,"BNCI2014008":8,"Nakanishi2015":10}
def ready(d):
    return all((p.folder(j)/"completion.json").exists() for j in p.jobs() if j[1]==d)
def export(d=None):
    cmd=["/home/lixinli/anaconda3/envs/labram/bin/python","-B","-u","-m","experiments.bidir.report_wcc_linear_scale_outer"]
    subprocess.run(cmd+(["--dataset",d] if d else []),check=True)
def main():
    done=set()
    while len(done)<len(COUNTS):
        for d in COUNTS:
            if d not in done and ready(d):
                export(d);done.add(d);print("[DATASET COMPLETE]",d,flush=True)
        if len(done)<len(COUNTS):time.sleep(60)
    export();print("[ALL COMPLETE]",flush=True)
if __name__=="__main__":main()


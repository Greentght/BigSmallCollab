"""Export each completed dataset, then the complete C grid."""
import os,time,subprocess
from pathlib import Path
root=Path("/data1/llx/BigSmallcollab/results/bidir")
a=root/"wcc_linear_alignment_grid_outer_v4"
b=root/"wcc_linear_alignment_grid_erp_mirepnet_v4"
out=Path("/home/lixinli/BigSmallCollab/results/wcc_linear_alignment_grid_outer_report_v1")
datasets={"BNCI2014001":9,"BNCI2014008":8,"Nakanishi2015":10}
def ready(ds,n):
    return all(((b if t=="mirepnet" and ds!="BNCI2014001" else a)/"runs"/t/ds/f"s{s}_seed{z}"/"completion.json").exists()
        for t in ("neurogpt","cbramod","mirepnet") for s in range(1,n+1) for z in (666,667,668))
def export(*args):
    subprocess.run(["/home/lixinli/anaconda3/envs/labram/bin/python","-B","-u","-m","experiments.bidir.report_wcc_linear_grid",*args],check=True)
def main():
    done=set()
    while len(done)<len(datasets):
        for ds,n in datasets.items():
            if ds not in done and ready(ds,n):
                export("--dataset",ds);done.add(ds)
                print("[DATASET COMPLETE]",ds,flush=True)
        if len(done)<len(datasets):time.sleep(60)
    export()
    print("[ALL COMPLETE]",flush=True)
if __name__=="__main__":main()


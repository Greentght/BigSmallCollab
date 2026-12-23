"""Postprocess frozen probe results and verify matched references."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
import csv,json
from pathlib import Path
import numpy as np
from experiments.bidir.run_mi_probe_alignment_20261217 import OUT,GROUPS,stat,write,p
def main():
    with (OUT/"folds.csv").open() as f: rows=list(csv.DictReader(f))
    for r in rows:
        for k in r:
            if k not in ("student","group"):r[k]=float(r[k]) if k not in ("converged",) else r[k]
        r["subject"]=int(r["subject"]);r["seed"]=int(r["seed"])
    with Path("results/mi_pretrained_structure_20261216/classification_folds.csv").open() as f:
        old={(int(r["subject"]),int(r["seed"]),r["student"]):r for r in csv.DictReader(f) if r["condition"]=="A" and r["model"]=="mirepnet"}
    with (Path("results/mi_structure_probes_20261216")/"pair_classification_folds.csv").open() as f:
        oldr={(int(r["subject"]),int(r["seed"]),r["student"]):r for r in csv.DictReader(f) if r["teacher"]=="mirepnet"}
    assert len(old)==len(oldr)==81 and len(rows)==486
    for r in rows:
        key=(r["subject"],r["seed"],r["student"])
        assert abs(r["H"]-float(old[key]["H"]))<1e-8
        assert abs(r["H_predJT"]-float(old[key]["H_predJ"]))<1e-8
        if r["group"]=="R":assert abs(r["H_predJS"]-float(oldr[key]["H_predJS"]))<1e-8,(key,r["H_predJS"],oldr[key]["H_predJS"])
    keys=("H_predJS","probe_BA","JS_JT","true_Q","true_R2","teacher_alignment_R2","teacher_alignment_Q","teacher_pearson","teacher_variance_ratio")
    def vals(student,group,metric):
        return np.array([np.mean([r[metric] for r in rows if r["subject"]==sub and r["group"]==group and (student=="all_students" or r["student"]==student)]) for sub in range(1,10)])
    contrasts=[]
    for student in p.STUDENTS+("all_students",):
        for a,b in (("T_CE","T"),("M_CE","M"),("R_CE","R"),("T","R"),("T_CE","R_CE"),("M","R"),("M_CE","R_CE")):
            for k in keys:
                contrasts.append(dict(student=student,contrast=a+"-"+b,metric=k,**stat(vals(student,a,k)-vals(student,b,k))))
        for g in GROUPS:
            for a,b in (("H_predJS","H"),("H_predJS","H_predJT"),("JS_JT","H_predJT"),("JS_JT","H_predJS"),("probe_BA","H"),("H_predJT","H")):
                contrasts.append(dict(student=student,contrast=g+":"+a+"-"+b,metric="BA_pp",**stat(vals(student,g,a)-vals(student,g,b))))
    write("paired_reference_contrasts.csv",contrasts)
    audit=json.loads((OUT/"audit.json").read_text())
    audit["additional_checks"]="All 486 H and H+JT values match prior MIRepNet A to 1e-8; all 81 R H+JS values match previous student ridge probe. No additional fitting."
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    report=OUT/"report.md"
    report.write_text(report.read_text().split("\n## Paired comparisons")[0])
    with report.open("a") as f:
        f.write("\n## Paired comparisons\n\nAll differences use subject-level means across three seeds and three students, with descriptive paired 95% t intervals (9 subjects).\n\n")
        f.write("| Contrast | H+JS BA difference (pp) | Probe BA difference (pp) | True Q difference | Teacher R² difference |\n|---|---:|---:|---:|---:|\n")
        for a,b in (("T_CE","T"),("M_CE","M"),("R_CE","R"),("T","R"),("T_CE","R_CE")):
            cells=[]
            for k in ("H_predJS","probe_BA","true_Q","teacher_alignment_R2"):
                st=stat(vals("all_students",a,k)-vals("all_students",b,k));cells.append(f'{st["mean"]:+.3f} [{st["lo"]:+.3f}, {st["hi"]:+.3f}]')
            f.write("| "+a+" − "+b+" | "+" | ".join(cells)+" |\n")
        f.write("\n| Group | H+JS − H (pp) | H+JS − H+JT (pp) | Teacher-target Q | Teacher variance ratio | True R² |\n|---|---:|---:|---:|---:|---:|\n")
        for g in GROUPS:
            cells=[]
            for k in ("H","H_predJT"):
                st=stat(vals("all_students",g,"H_predJS")-vals("all_students",g,k));cells.append(f'{st["mean"]:+.2f} [{st["lo"]:+.2f}, {st["hi"]:+.2f}]')
            f.write(f'| {g} | {cells[0]} | {cells[1]} | {vals("all_students",g,"teacher_alignment_Q").mean():.3f} | {vals("all_students",g,"teacher_variance_ratio").mean():.3f} | {vals("all_students",g,"true_R2").mean():.3f} |\n')
        f.write("\nTeacher-target Q compares within-class differences against the teacher's validation predictions. Teacher R² compares predictions against the teacher's training-mean constant. Variance ratio is the summed validation prediction variance divided by teacher prediction variance. Pearson averages valid coordinate correlations. True Q/R² use measured J. The teacher's own true Q/R² are in overall.csv and summary.csv. All H and H+JT values reproduce the prior A results; R H+JS reproduces the previous student probe. Full student-specific paired intervals and direction counts are in paired_reference_contrasts.csv.\n")
    with report.open("a") as f:
        f.write("\n| Group | JS+JT − H+JT (pp) | JS+JT − H+JS (pp) |\n|---|---:|---:|\n")
        for g in GROUPS:
            cells=[]
            for k in ("H_predJT","H_predJS"):
                st=stat(vals("all_students",g,"JS_JT")-vals("all_students",g,k))
                cells.append(f'{st["mean"]:+.2f} [{st["lo"]:+.2f}, {st["hi"]:+.2f}]')
            f.write(f'| {g} | {cells[0]} | {cells[1]} |\n')
    print("SUPPLEMENT_COMPLETE",len(contrasts),flush=True)
if __name__=="__main__":main()


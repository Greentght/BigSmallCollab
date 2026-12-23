"""Wait for the complete class-only experiment before publishing its report."""
import time, subprocess, sys
from pathlib import Path
root=Path("/data1/llx/BigSmallcollab/results/bidir/class_only_all45_v1/runs")
while True:
    n=sum(1 for _ in root.glob("*/*/*/G/result.json"))
    print("completed",n,"of 1269",flush=True)
    if n==1269:break
    if n>1269:raise RuntimeError("Unexpected duplicate results")
    time.sleep(60)
subprocess.run([sys.executable,"-B","-m","experiments.bidir.report_class_only_all45"],check=True)

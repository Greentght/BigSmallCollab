"""Correct zero-based MI reference lookup for the frozen grid worker."""
import argparse
from experiments.bidir import wcc_linear_grid_v4 as p
from experiments.bidir import wcc_mi_matched_inner as matched
original=matched.build
def build(name,teacher,job,split,frozen,device):
    ds,subject,seed=job
    return original(name,teacher,(ds,subject-1,seed),split,frozen,device)
matched.build=build
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--folder");a.add_argument("--gpu",type=int);a.add_argument("--worker",type=int,nargs="+");v=a.parse_args()
    p.check(v.folder==str(p.ROOT),"invalid output")
    p.worker(v.gpu,v.worker)


"""Dispatch-visible entry point for independent WCC tuning workers."""
import argparse
from experiments.bidir.wcc_perwin_tune import worker
import torch
if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--gpu",type=int,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    worker(args.gpu)

#!/usr/bin/env bash
set -euo pipefail
cd /data1/llx/BigSmallcollab/migrations/wcc_csp_strength_v1
set -o noclobber
exec > /data1/llx/BigSmallcollab/results/bidir/wcc_csp_strength_v1/queue_resume_v2.log 2>&1
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/home/lixinli/anaconda3/envs/labram/bin/python
"$PY" -u -B -m experiments.bidir.run_wcc_csp_strength_resume_v2 --selftest
"$PY" -u -B -m experiments.bidir.queue_wcc_csp_strength_resume_v2

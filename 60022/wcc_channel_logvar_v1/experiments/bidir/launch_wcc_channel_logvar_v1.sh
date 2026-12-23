#!/usr/bin/env bash
set -euo pipefail
cd /data1/llx/BigSmallcollab/migrations/wcc_channel_logvar_v1
set -o noclobber
exec > /data1/llx/BigSmallcollab/results/bidir/wcc_channel_logvar_v1/launch_v1.log 2>&1
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export BIGSMALLCOLLAB_CPU_THREADS=1
PY=/home/lixinli/anaconda3/envs/labram/bin/python
nice -n 10 "$PY" -u -B -m experiments.bidir.run_wcc_channel_logvar_v1 --selftest
nice -n 10 "$PY" -u -B reproducibility/wcc_channel_logvar_oof_v1.py
nice -n 10 "$PY" -u -B -m experiments.bidir.queue_wcc_channel_logvar_v1

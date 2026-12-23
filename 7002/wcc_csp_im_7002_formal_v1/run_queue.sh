#!/usr/bin/env bash
set -euo pipefail
cd /home/lixinli/BigSmallCollab
SRC=/data/llx/BigSmallcollab/migrations/wcc_csp_im_7002_xcheck_v1/source
MIG=/data/llx/BigSmallcollab/migrations/wcc_csp_im_7002_formal_v1
ROOT=/data/llx/BigSmallcollab/results/bidir/wcc_csp_im_7002_shard_v1
export BIGSMALLCOLLAB_SHARED_ROOT=/data/llx
export BIGSMALLCOLLAB_ALEXMI_ROOT=/data/llx/AlexMI/wide_fre_band
export WCC_CSP_IM_ROOT="$ROOT"
export WCC_CSP_IM_SOURCE="$SRC"
export PYTHONPATH="$SRC"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 BIGSMALLCOLLAB_CPU_THREADS=1
exec /home/lixinli/anaconda3/envs/labram/bin/python -u -B "$MIG/queue_tail.py"

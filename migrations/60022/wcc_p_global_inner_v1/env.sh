set -eu
cd /data1/llx/BigSmallcollab/migrations/wcc_csp_strength_v1
export PYTHONPATH=/data1/llx/BigSmallcollab/migrations/wcc_csp_strength_v1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 BIGSMALLCOLLAB_CPU_THREADS=1 LOKY_MAX_CPU_COUNT=1 PYTHONDONTWRITEBYTECODE=1
export B=/data1/llx/BigSmallcollab/migrations/wcc_p_global_inner_v1 W=/data1/llx/BigSmallcollab/results/bidir/wcc_p_global_inner_v1 PY=/home/lixinli/anaconda3/envs/labram/bin/python SRC=/data1/llx/BigSmallcollab/migrations/wcc_csp_strength_v1
ulimit -c 0

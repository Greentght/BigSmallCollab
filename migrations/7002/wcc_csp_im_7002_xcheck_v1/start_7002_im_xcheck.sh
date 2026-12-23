#!/usr/bin/env bash
set -euo pipefail
OUT=/data/llx/BigSmallcollab/results/bidir/wcc_csp_im_7002_xcheck_v1
SRC=/data/llx/BigSmallcollab/migrations/wcc_csp_im_7002_xcheck_v1/source
mkdir -p "$OUT/logs"
LOG="$OUT/logs/AlexMI_neurogpt_s0_z666.log"
PIDFILE="$OUT/AlexMI_neurogpt_s0_z666.pid"
if [ -e "$PIDFILE" ]; then
  OLD_PID="$(cat "$PIDFILE")"
  if kill -0 "$OLD_PID" 2>/dev/null; then
    echo "already running pid=$OLD_PID" >&2
    exit 1
  fi
  mv "$PIDFILE" "$PIDFILE.initial_start_failure"
  if [ -e "$LOG" ]; then
    mv "$LOG" "$LOG.initial_start_failure"
  fi
fi
cd "$SRC"
BIGSMALLCOLLAB_SHARED_ROOT=/data/llx PYTHONPATH="$SRC" \
  /home/lixinli/anaconda3/envs/labram/bin/python -c \
  'import experiments, experiments.bidir.run_wcc_csp_im_v1 as r; assert experiments.__file__.startswith(r.__file__.split("/experiments/")[0]); print(r.__file__)'
nohup nice -n 19 env \
  BIGSMALLCOLLAB_SHARED_ROOT=/data/llx \
  BIGSMALLCOLLAB_ALEXMI_ROOT=/data/llx/AlexMI/wide_fre_band \
  WCC_CSP_IM_ROOT="$OUT" \
  PYTHONPATH="$SRC" \
  CUDA_VISIBLE_DEVICES=6 \
  /home/lixinli/anaconda3/envs/labram/bin/python -m experiments.bidir.run_wcc_csp_im_v1 \
  --teacher neurogpt --dataset AlexMI --subject 0 --seed 666 --gpu 0 \
  >"$LOG" 2>&1 </dev/null &
PID=$!
printf '%s\n' "$PID" > "$PIDFILE"
sleep 2
kill -0 "$PID"
printf 'pid=%s\ngpu_physical=6\nlog=%s\n' "$PID" "$LOG"

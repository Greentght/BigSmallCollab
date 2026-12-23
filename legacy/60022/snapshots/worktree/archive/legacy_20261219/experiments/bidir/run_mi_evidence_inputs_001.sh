#!/usr/bin/env bash
set -euo pipefail
cd /home/lixinli/BigSmallCollab
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
D=/data1/llx/BigSmallcollab/results/bidir/mi_evidence_interventions_001_3seed_v1/logs
PY=/home/lixinli/anaconda3/envs/labram/bin/python
SCRIPT=experiments/bidir/prepare_mi_evidence_interventions_001.py
echo "WAIT_PILOT $(date -Is)"
while ! grep -q '^PILOT_COMPLETE 1 4704 2352 2352' "$D/inputs_pilot_retry10.log" 2>/dev/null; do
  if ! tmux has-session -t mi_evidence_001_inputs 2>/dev/null; then
    echo "PILOT_FAILED_OR_EXITED"; exit 1
  fi
  sleep 15
done
echo "PILOT_PASS $(date -Is)"
declare -a lists=("" "" "")
i=0
for s in {1..9}; do
  for seed in 666 667 668; do
    if [[ "$s:$seed" != "1:666" ]]; then
      w=$((i%3)); lists[$w]="${lists[$w]}${lists[$w]:+,}$s:$seed"; i=$((i+1))
    fi
  done
done
declare -a pids=()
for w in 0 1 2; do
  echo "START_WORKER $w ${lists[$w]}"
  nice -n 10 "$PY" -B -u "$SCRIPT" --fold-list "${lists[$w]}" --no-global > "$D/inputs_worker_${w}.log" 2>&1 &
  pids+=("$!")
done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
if ((failed)); then echo WORKER_FAILED; exit 1; fi
echo "WORKERS_PASS $(date -Is)"
nice -n 10 "$PY" -B -u "$SCRIPT" > "$D/inputs_finalize.log" 2>&1
echo "FINALIZED $(date -Is)"

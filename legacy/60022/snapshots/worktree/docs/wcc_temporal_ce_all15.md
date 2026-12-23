# WCC Temporal-CE All-15 Control (Ground-Truth Label Replacement for WCC-Final)

## Purpose

This controlled experiment evaluates **Arm I (`Temporal CE`)** — replacing the
teacher KD loss in the original `WCC-Final` shared-linear 4-window student head
with **ground-truth per-window label cross-entropy (`τ=1`, equal trial weights,
no teacher)** — across all 5 MI datasets on the standard 30/70 outer-test
protocol, matching the frozen 45-cell `WCC-Final` release
(`results/wcc_final_all45_100_v1/report.md`).

Because all 15 `(dataset, student)` student and shared-head recipes in
`configs/methods/wcc_final_all45.yaml` are identical across the three teachers
(`CBraMod`, `MIRepNet`, `NeuroGPT`), this teacher-free control runs once per
`(dataset, student, subject, seed)`:
- **5 MI datasets**: `BNCI2014001` (9), `BNCI2014001-4` (9), `BNCI2014004` (9),
  `BNCI2015001` (12), `AlexMI` (8) = 47 subjects
- **3 student architectures**: `IFNet`, `EEGNet`, `ADFCNN`
- **3 seeds**: `666`, `667`, `668`
- **Total formal runs**: `47 × 3 × 3 = 423` student runs (mapping directly to
  all 45 cells of `WCC-Final`).

## Protocol & Parity

- **Method YAML**: `configs/methods/wcc_temporal_ce_all15.yaml` (parameters only).
- **Student head**: Original single shared linear 4-window readout from
  `experiments/bidir/run_wcc_final.py` (`TemporalCAM` for IFNet/EEGNet,
  `BranchAlignedADFReceiver` for ADFCNN; `target_steps=4`, `alpha=0.5`,
  `head_seed_offset=910007`), with NO residual head or per-window independent head.
- **Training objective**:
  `loss = F.cross_entropy(main, y, label_smoothing=native_ls) + lam(epoch) * F.cross_entropy(z, y[:, None].expand(-1, 4))`
  where `lam(epoch)` uses the exact `WCC-Final` schedule (`warmup_epochs=5`,
  `ramp_epochs=5`, `kd_weight=0.50`) and auxiliary head LR equals
  `native_lr * student_head_lr_mult[student] * max(1, 40 / N_cal)`
  (`IFNet 0.4x`, `EEGNet 20.0x`, `ADFCNN 20.0x`).
- **Pre-training gate**: 3 zero-aux (`kd_weight=0.0`) parity runs
  (`BNCI2014001/ifnet`, `BNCI2014001/eegnet`, `BNCI2014004/adfcnn`, `s0/seed666`)
  must produce 0 differing predictions against the retained frozen `Student CE`.
- **Folding gate**: Every run verifies literal folding (`< 1e-4` max logit &
  output diff, 0 differing predictions, 0 extra parameters, 0 extra FLOPs, 0 hooks).

## Storage & Execution

- External raw runs, `frozen.json`, and queue logs:
  `/data1/llx/BigSmallcollab/results/bidir/wcc_temporal_ce_all15_v1/`
- Compact reports (`report.md`, `summary.json`, `summary.csv`, `summary_15cell.csv`,
  `paired_deltas.csv`, `wcc_temporal_ce_all15_accuracy_3seed_colored.xlsx`):
  `results/wcc_temporal_ce_all15_100_v1/`
- Run inside named `tmux` session `wcc_temporal_ce_all15` using `labram` env,
  single CPU thread, `nice -n 10`, `--workers 4`, `--poll-seconds 10`.

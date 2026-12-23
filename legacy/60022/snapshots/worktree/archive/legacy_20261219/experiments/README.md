# experiments

`experiments/` is the formal experiment layer.

## YAML entrypoints

Distill and fusion both use the shared loader and the same runtime controls:

```bash
python experiments/distill/run_distill.py --config configs/experiments/distill_kd.yaml --gpu 0
python experiments/fusion/run_fusion.py --config configs/experiments/fusion_concat_mlp.yaml --gpu 0

# LOSO: choose a dataset/seed subset at launch time
python experiments/distill/run_distill.py --config configs/experiments/loso/distill_kd.yaml \
  --datasets BNCI2014004 --seeds 666 --variants kd kd_masked mmd kd_mmd --gpu 0
python experiments/fusion/run_fusion.py --config configs/experiments/loso/fusion.yaml \
  --datasets BNCI2014004 --seeds 666 --variants concat avg gate --gpu 0
```

Few-shot method YAMLs remain in `configs/experiments/`. LOSO method YAMLs are
in `configs/experiments/loso/`. `distill_kd.yaml` groups the KD, masked KD,
MMD, and KD+MMD variants; `fusion.yaml` groups concat, average-probability,
and gate fusion. Use `--variants` to choose one or more entries.

Each file has a `pairs` list with one entry per selected big-model/small-model
combination. Distillation pairs define shared `kd` and `mmd` component settings;
the `kd_masked` variant reuses the KD parameters. Fusion pairs hold a separate
parameter/grid block for each fusion variant. Distill automatically adds the
student scratch baseline unless `include_baseline: false`; fusion automatically
adds `big_only` and `small_only` unless `include_controls: false`. Base/control
methods therefore do not get their own YAML files.

`distill_mi.yaml` is a subject-wise few-shot pilot for MIRepNet → IFNet. It
always expands exactly `Base`, `KD_all`, and `CE_MI`; `lam_mi: 0.1` is fixed as
the pilot value and is not selected using evaluation data. It has no LOSO
configuration.

LOSO configs use the same dataset/model pair matrices where that method has an
established LOSO recipe. Dataset/model-limited methods list only their supported
scope; no unrun combinations are inferred. The source-refresh distillation
family keeps its four paired KD/feature/warm-up conditions together in
`configs/experiments/loso/source_refresh_distillation.yaml` because they share
one teacher-target/cache protocol and are dispatched as one experiment.

For ten CE-only warmup epochs followed by ordinary KD, use the same LOSO YAML:

```bash
python -B -m experiments.distill.run_distill \
  --config configs/experiments/loso/distill_kd.yaml \
  --variants warmup10_kd --seeds 666 667 668 --gpu 0 --resume
```

`warmup10_kd` uses each pair's fixed KD component parameters without expanding
its tuning grid. The ten CE epochs count toward the YAML's total epoch budget
(currently 100); the optimizer and cosine schedule continue through epoch 11.
It covers all configured datasets and teacher/student pairs and retains the
shared supervised baseline. Results record `KD_warmup10` and the warmup length.

For KD plus native feature cosine alignment, select `--variants kd_feature`
with the same command. It covers all five datasets and six teacher/student
pairs, using fixed KD and `feature.params.lam_feat` values (currently 0.5).
There is no CE-only warmup for this variant. The trained linear feature
projector is retained in the student checkpoint for later reuse.

For the warmup version of KD+feature, use `--variants warmup10_kd_feature`
with the same LOSO command. Epochs 1-10 train CE only; epochs 11-100 train
CE+KD+cosine feature loss with each pair's fixed KD and feature parameters.
The optimizer and cosine schedule continue through the switch. The trained
projector is retained and validated when reusing a completed result.

The loader merges model defaults, pair values, dataset overrides, and the current
grid cell, validates fields, expands dataset/protocol/pair/grid combinations, and
writes a sibling <name>.resolved.yaml next to the output CSV. Legacy direct CLI
flags remain available for historical reproduction but are deprecated.
Use `--datasets`, `--seeds`, and `--variants` to run a subset of a method
matrix. Add `--resume` to continue the same output with another subset.

Single-model finetune/export commands for the three big models. Dataset YAML files
only define dataset facts and shared split policy; model YAML files define
``finetune.defaults`` plus per-dataset/per-protocol hyperparameters.

```bash
DATASETS=(BNCI2014001 BNCI2014001-4 BNCI2014004 BNCI2015001 AlexMI)
GPU=7

# MIRepNet: fewshot
for ds in "${DATASETS[@]}"; do
  conda run -n mirepnet python experiments/finetune/finetune.py \
    --model mirepnet --dataset "$ds" --protocol fewshot --gpu "$GPU" \
    --out_csv "results/mirepnet_${ds}_fewshot.csv"
done

# MIRepNet: LOSO
for ds in "${DATASETS[@]}"; do
  conda run -n mirepnet python experiments/finetune/finetune.py \
    --model mirepnet --dataset "$ds" --protocol loso --gpu "$GPU" \
    --out_csv "results/mirepnet_${ds}_loso.csv"
done

# CBraMod: fewshot
for ds in "${DATASETS[@]}"; do
  conda run -n cbramod python experiments/finetune/finetune.py \
    --model cbramod --dataset "$ds" --protocol fewshot --gpu "$GPU" \
    --out_csv "results/cbramod_${ds}_fewshot.csv"
done

# CBraMod: LOSO
for ds in "${DATASETS[@]}"; do
  conda run -n cbramod python experiments/finetune/finetune.py \
    --model cbramod --dataset "$ds" --protocol loso --gpu "$GPU" \
    --out_csv "results/cbramod_${ds}_loso.csv"
done

# LaBraM: fewshot
for ds in "${DATASETS[@]}"; do
  conda run -n labram python experiments/finetune/finetune.py \
    --model labram --dataset "$ds" --protocol fewshot --gpu "$GPU" \
    --out_csv "results/labram_${ds}_fewshot.csv"
done

# LaBraM: LOSO
for ds in "${DATASETS[@]}"; do
  conda run -n labram python experiments/finetune/finetune.py \
    --model labram --dataset "$ds" --protocol loso --gpu "$GPU" \
    --out_csv "results/labram_${ds}_loso.csv"
done
```

`--out_csv` writes one result CSV with `subject,seed,test_acc_pct`. The
`mean_acc_pct` / `std_acc_pct` summary is printed to stdout, not written as a
second file. Existing artifacts are skipped by default and included in the CSV
when readable; append `--force` only when you intentionally want to retrain and
overwrite them. Finetune does not create a log file by default; pass
`--log_file results/logs/<model>_<dataset>_<protocol>.log` to tee stdout/stderr
to a persistent log file.

Directory roles:

- `finetune/` — single-model finetune + artifact export; it provides the shared teacher/student artifacts.
- `distill/run_distill.py` — method-centric YAML distillation runner with automatic Base control.
- `fusion/run_fusion.py` — YAML-driven current artifact fusion runner.
- `bidir/` and `mask/` — historical negative-result reproduction drivers.

The old D0-onward fusion archive remains in the `pre-consolidation` tag; this tree only uses the current unified fusion implementation.

Reusable collaboration algorithms belong in `collab/`. Verification/tooling
belongs in `scripts/`.

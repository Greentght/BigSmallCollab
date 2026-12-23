# Experiment index

This file maps the active entry points and comparisons. Scientific protocol detail lives in [reproducibility and data preparation](docs/reproducibility.md). Environment, data, weights, and a training command template are in the [README](README.md).

## Active registry

The candidate has five MI tasks, three teacher backbones, three student backbones, and seeds 666, 667, and 668. The active recipes are selected from `configs/final/`. Registry entry counts are given below. They describe available configurations, not completed experiments.

| Method | Entries | Role in the comparison | Training schedule |
|---|---:|---|---|
| `cg_tkd` | 45 | CSP-guided temporal knowledge distillation, the primary method | 100-epoch teacher and student trajectories |
| `tkd` | 45 | Direct temporal-distillation comparison without CSP-derived window weighting | 100-epoch teacher and student trajectories |
| `student_ce` | 15 | Native supervised student reference | Independent student recipe |
| `teacher_ce_100` | 15 | Native supervised teacher reference | 100 epochs |
| `kd_offline` | 45 | Conventional whole-trial offline KD comparison | 10-epoch fine-tuned teacher and 100-epoch student |

Each pair method has five tasks × three teachers × three students = 45 entries. The single-model methods have five tasks × three model entries = 15 each. `kd_offline` matches the student recipe to its corresponding `student_ce` entry. Its teacher schedule differs from CG-TKD and TKD, so it is a method reference rather than a teacher-budget-matched direct control. TKD is the direct no-CSP temporal-distillation comparison.

Use `--method cg-tkd` for CG-TKD. Its Python-safe recipe ID is `cg_tkd`, while the TKD control uses `--method tkd`. The former CLI IDs `wcc_p` and `wcc` remain available for old plans and queued jobs.

The active dataset identifiers are `BNCI2014001`, `BNCI2014001-4`, `BNCI2014004`, `BNCI2015001`, and `AlexMI`. Teacher keys are `mirepnet`, `cbramod`, and `neurogpt`. Student keys are `ifnet`, `eegnet`, and `adfcnn`. For a pair, use the lowercase key `<teacher>_<student>`, such as `neurogpt_eegnet`. Only these MI tasks and entries are active in this candidate. LOSO, few-shot, ERP, and SSVEP settings are outside this runner.

## Evaluation boundary

For each subject and seed, the current protocol stratifies trials into 30% calibration and 70% held-out outer test. Seeds are 666, 667, and 668. The primary metric is trial accuracy. The method-specific internal signals, including CG-TKD's calibration-only three-fold CSP+LDA out-of-fold window probabilities, are computed from calibration trials. Those signals do not turn outer-test trials into validation data. Keep calibration-set selection and diagnostics distinct from final outer-test accuracy. Do not select or tune from outer-test results.

The current protocol is per-subject calibration/test evaluation. It does not provide a LOSO or few-shot training entry point. Refer to [the detailed protocol](docs/reproducibility.md) for task sessions, source layout, preprocessing, and implementation boundaries.

## No-training commands

Run from the repository root. These commands inspect registration, dependencies, and a resolved plan. Subject indices are one-based.

```bash
python -B -m experiments --help
python -B -m experiments check
python -B -m experiments list --method cg-tkd --dataset BNCI2014001-4
python -B -m experiments plan --method cg-tkd --dataset BNCI2014001-4 --key neurogpt_eegnet --subject 1 --seed 666
python -B -m experiments plan --params-only --method cg-tkd --dataset BNCI2014001-4 --key neurogpt_eegnet --subject 1 --seed 666
python -B -m experiments report
python -B -m experiments verify RUN_ID_A RUN_ID_B
```

`plan` prints a resolved plan and its configuration hash. `--params-only` prints the selected final entry. `report` summarizes available checkout report rows. `verify` checks two retained run identities and predictions. None starts training. The README contains the data-free unit-test command and its scope.

## Training

A training invocation requires a unique `--run-id`, a named tmux session, and `--confirm-train`. The `train` action starts model training. Use the interpreter and Git path from the tested server environment, set external data and artifact roots, and keep an individual log under the external artifact root. The [README training example](README.md#training-example) is a timestamped template. For MIRepNet teacher entries, also set the helper interpreter and use `nice -n 10` as documented there.

The CLI does not launch a multi-subject sweep. Run one subject and seed per `train` invocation, assigning a distinct run ID and log path to each. Before any run, resolve and review its `plan.json` output and compare the selected recipe, pair, subject, seed, and split with the intended protocol.

## Output locations and interpretation

Generated caches, source snapshots, per-run artifacts, predictions, and model weights belong under `BSC_ARTIFACT_ROOT`. The active runtime places each run under `BSC_ARTIFACT_ROOT/results/runs/<run-id>/`. Compact per-run report JSON is stored under the checkout's real `results/runs/` directory and is ignored by Git. Do not symlink that report directory to external storage. The run record and artifact manifest are documented in [reproducibility and data preparation](docs/reproducibility.md).

There are no performance results in this candidate. A configuration count, successful `check`, resolved `plan`, or unit test is not evidence of model accuracy. Report measured internal diagnostics and outer-test metrics separately, with their run IDs and provenance.

# CG-TKD for EEG Motor-Imagery Decoding

CG-TKD is a CSP-guided temporal knowledge-distillation method for subject-specific motor-imagery EEG classification. This candidate contains CG-TKD and four required comparison methods. The active registry has exactly 45 `cg_tkd`, 45 `tkd`, 15 `student_ce`, 15 `teacher_ce_100`, and 45 `kd_offline` entries. These are configuration counts, not completed-run counts or performance claims.

Start with the [daily workflow for Codex](docs/version_control.md#daily-workflow), [experiment index](EXPERIMENTS.md), [reproducibility and data preparation](docs/reproducibility.md), [version and archive policy](docs/version_control.md), and [third-party notices](THIRD_PARTY_NOTICES.md).

## Scope and status

The active benchmark contains five MI tasks, nine teacher–student pairs, and seeds 666, 667, and 668. Each task uses a per-subject calibration/test split. Calibration data support model fitting and internal diagnostics. The held-out test trials are reserved for outer-test evaluation. The repository contains no EEG recordings, pretrained weights, checkpoints, or result claims. Current supported tasks and the exact evaluation protocol are listed in [reproducibility and data preparation](docs/reproducibility.md).

No project-wide license has been selected. Model code, data, and pretrained checkpoints may have separate upstream terms. Review the [third-party notices](THIRD_PARTY_NOTICES.md) before redistribution.

## Reference environment

The tested reference environment is named `labram` and uses Linux x86_64, Python 3.10.18, PyTorch 2.1.0+cu118, NumPy 1.24.3, SciPy 1.15.3, MNE 1.11.0, scikit-learn 1.7.2, PyYAML 6.0.3, pandas 2.0.3, and einops 0.8.2. Install the CUDA 11.8 PyTorch wheel separately, then the listed Python dependencies.

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.1.0+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

For a different Python or CUDA platform, use a compatible PyTorch 2.1.0 build and record the imported environment with `python -B -m experiments env`. This command does not train a model.

## Data, weights, and generated files

Set paths explicitly. The project does not download or redistribute datasets or weights. Point BSC_DATA_ROOT to the parent of the task directories, BSC_ARTIFACT_ROOT to an external project-artifact directory, and BSC_PRETRAINED_WEIGHTS to an authorized checkpoint directory. Site-specific mount points are deployment settings and are intentionally kept out of this public README.

```bash
export BSC_DATA_ROOT=/path/to/shared-eeg-datasets
export BSC_ARTIFACT_ROOT=/path/to/project-artifacts
export BSC_PRETRAINED_WEIGHTS=/path/to/pretrained-weights
export MIREPNET_WEIGHT=/path/to/mirepnet.pth
export CBRAMOD_WEIGHT=/path/to/cbramod.pth
export NEUROGPT_WEIGHT=/path/to/neurogpt/pytorch_model.bin
export NEUROGPT_CHANNEL_MATRIX=/path/to/neurogpt/tMatrix_value.npy
export MIREPNET_PYTHON=/path/to/mirepnet-preprocess-python
```

`BSC_DATA_ROOT` contains `BNCI2014001/wide_fre_band/`, `BNCI2014004/wide_fre_band/`, `BNCI2015001/wide_fre_band/`, and `AlexMI/wide_fre_band/`. The four-class BNCI2014001 task shares the BNCI2014001 source. The dataset license and access terms remain with each provider.

For 22-channel NeuroGPT runs on `BNCI2014001` and `BNCI2014001-4`, provide the author-supplied `tMatrix_value.npy` associated with the NeuroGPT model materials. The candidate does not include it, and the [upstream public README](https://github.com/wenhui0206/NeuroGPT) has no direct download link. Obtain an authorized copy from the model provider or an existing authorized model bundle. Do not generate a replacement. The loader expects a finite 22×22 NumPy array with SHA-256 `a29357ce87f4dcaf757628b67f12728ac442d28a82da1807f171454de78e40a2`. Other channel counts use the configured trainable mapping and do not consume this fixed matrix.

MIRepNet teacher runs prepare CPU inputs in an external cache. Set `MIREPNET_PYTHON` to an interpreter with the pinned helper dependencies in [`requirements-mirepnet-preprocess.txt`](requirements-mirepnet-preprocess.txt), plus a compatible PyTorch install. The helper validates NumPy 1.24.4, SciPy 1.11.4, and MNE 1.6.1. Its default is the current interpreter, which fails this check in the main reference environment. Launch MIRepNet training at nice level 10 or higher with `nice -n 10`.

Run artifacts, caches, and model weights live under `BSC_ARTIFACT_ROOT`. Compact user-facing per-run report JSON files live under the checkout's real `results/runs/` directory. That directory is ignored by Git and must not be symlinked to external storage. Keep datasets and generated artifacts out of the source checkout. See the [version and archive policy](docs/version_control.md) for Git and result handling.

## No-training checks and plans

From the repository root, inspect the supported entries and resolve a concrete plan. Subject numbers are one-based. These commands do not train.

```bash
python -B -m experiments --help
python -B -m experiments env
python -B -m experiments check
python -B -m experiments list --method cg-tkd --dataset BNCI2014001-4
python -B -m experiments plan --method cg-tkd --dataset BNCI2014001-4 --key neurogpt_eegnet --subject 1 --seed 666
python -B -m unittest discover -s tests
```

The public method name is CG-TKD, accepted as `--method cg-tkd`. Its Python-safe recipe ID is `cg_tkd`. TKD uses `--method tkd`. The former CLI IDs `wcc_p` and `wcc` remain accepted for existing plans and queued jobs. New commands and run IDs should use the canonical names.

The test suite includes synthetic mock-chain tests and import-only checks for all six model adapters. It does not require real datasets, checkpoints, or the NeuroGPT montage matrix. A check and plan invocation with the documented CG-TKD selection succeeded in the Python 3.10.18 `labram` environment. This is a configuration check, not a completed model run.

## Training example

The following template starts training if executed. It creates a timestamped tmux session and a unique external log path. Run it from the project worktree after setting the required data, artifact, and weight variables. Set BSC_PYTHON to the validated labram interpreter by absolute path. Set BSC_GIT_BIN_DIR to the directory containing the intended Git binary, then expose it only to the child process. This leaves system Git and Python defaults unchanged.

~~~bash
test -n "$BSC_PYTHON" || { echo "set BSC_PYTHON to the absolute labram interpreter" >&2; exit 2; }
test -n "$BSC_GIT_BIN_DIR" || { echo "set BSC_GIT_BIN_DIR to the Git tools directory" >&2; exit 2; }
test -n "$BSC_ARTIFACT_ROOT" || { echo "set BSC_ARTIFACT_ROOT to an external artifact directory" >&2; exit 2; }
run_id="cg_tkd_$(date -u +%Y%m%dT%H%M%SZ)"
project_root=$PWD
log_dir="$BSC_ARTIFACT_ROOT/logs"
mkdir -p "$log_dir"
log_path="$log_dir/$run_id.log"
tmux new-session -d -s "$run_id" -c "$project_root" \
  "export PATH='$BSC_GIT_BIN_DIR':\$PATH; \
   export BSC_GIT_EXECUTABLE='$BSC_GIT_BIN_DIR/git'; \
   exec '$BSC_PYTHON' -B -u -m experiments train \
   --method cg-tkd --dataset BNCI2014001-4 --key neurogpt_eegnet \
   --subject 1 --seed 666 --run-id $run_id --confirm-train \
   > '$log_path' 2>&1"
~~~

For an MIRepNet teacher key, set `MIREPNET_PYTHON` as described above and start the training process with `nice -n 10`. The example above uses NeuroGPT and does not need the MIRepNet helper. Training requires a named tmux session and `--confirm-train`.

## Included model code

The active adapters use MIRepNet, CBraMod, and NeuroGPT teachers with IFNet, EEGNet, and ADFCNN students. Other methods, data, checkpoints, caches, and archived experiments are outside the active candidate. The project-wide license and unresolved attribution items are recorded in [third-party notices](THIRD_PARTY_NOTICES.md).

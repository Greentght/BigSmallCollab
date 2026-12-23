# WCC-P for EEG Motor-Imagery Decoding

WCC-P is a CSP-guided temporal knowledge-distillation method for subject-specific motor-imagery EEG classification. This candidate contains the WCC-P method and four required comparisons:

- `wcc` is the direct no-CSP temporal-distillation control.
- `kd_offline` is conventional whole-trial offline KD. Its student recipe is matched to the corresponding supervised student entry. It uses a 10-epoch fine-tuned teacher and a 100-epoch student, so its teacher budget differs from WCC-P.
- `student_ce` is the supervised student baseline.
- `teacher_ce_100` is the independent 100-epoch teacher reference.

The active registry retains exactly 45 `wcc_p`, 45 `wcc`, 15 `student_ce`, 15 `teacher_ce_100`, and 45 `kd_offline` configuration entries. The entry counts represent five tasks with three teachers, three students, and nine teacher–student pairs as appropriate. They are configuration counts, not completed-run counts.

WCC-P and WCC use 100-epoch teacher and student trajectories. See [reproducibility and data preparation](docs/reproducibility.md) for the exact protocol, inputs, and evaluation boundary.

## Scope and status

The benchmark covers five MI tasks, nine teacher–student pairs, and seeds 666, 667, and 668. It evaluates accuracy on each subject's held-out trials. Calibration-set model selection and outer-test evaluation are kept separate. This repository does not include EEG recordings, checkpoints, pretrained weights, or result claims.

No project-wide license has been selected. Model code and pretrained checkpoints may be subject to their upstream terms. Review [third-party notices](THIRD_PARTY_NOTICES.md) before redistribution.

## Environment

The tested reference environment was named `labram` and used Linux x86_64, Python 3.10.18, PyTorch 2.1.0+cu118, NumPy 1.24.3, SciPy 1.15.3, MNE 1.11.0, scikit-learn 1.7.2, PyYAML 6.0.3, pandas 2.0.3, and einops 0.8.2. Install the CUDA 11.8 PyTorch wheel, then the listed Python dependencies.

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.1.0+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

For a machine with a different Python/CUDA platform, use a compatible PyTorch 2.1.0 build and record the resolved environment with `python -B -m experiments env`. The command does not train a model.

## External data and weights

Set paths explicitly. The project does not download or redistribute datasets or weights.

```bash
export BSC_DATA_ROOT=/path/to/shared-eeg-datasets
export BSC_ARTIFACT_ROOT=/path/to/wcc-p-artifacts
export BSC_PRETRAINED_WEIGHTS=/path/to/pretrained-weights
export MIREPNET_WEIGHT=/path/to/mirepnet.pth
export CBRAMOD_WEIGHT=/path/to/cbramod.pth
export NEUROGPT_WEIGHT=/path/to/neurogpt/pytorch_model.bin
export NEUROGPT_CHANNEL_MATRIX=/path/to/neurogpt/tMatrix_value.npy
export MIREPNET_PYTHON=/path/to/mirepnet-preprocess-python
```

`BSC_DATA_ROOT` contains `BNCI2014001/wide_fre_band/`, `BNCI2014004/wide_fre_band/`, `BNCI2015001/wide_fre_band/`, and `AlexMI/wide_fre_band/`. The four-class BNCI2014001 task shares the BNCI2014001 directory. BNCI source-directory entries in `configs/datasets/` are relative to `BSC_DATA_ROOT`, and the AlexMI reader uses the same root. The dataset license and access terms remain with each data provider.

For 22-channel NeuroGPT runs on `BNCI2014001` and `BNCI2014001-4`, provide the author-supplied `tMatrix_value.npy` associated with the NeuroGPT model materials. The candidate does not include it, and the [upstream public README](https://github.com/wenhui0206/NeuroGPT) has no direct download link, so obtain an authorized copy from the model provider or an existing authorized model bundle. Do not generate a replacement. The loader expects a finite 22×22 NumPy array and checks SHA-256 `a29357ce87f4dcaf757628b67f12728ac442d28a82da1807f171454de78e40a2`. Other channel counts use the configured trainable mapping and do not consume this fixed matrix.

MIRepNet teacher runs create CPU preprocessing inputs in an external cache. Set `MIREPNET_PYTHON` to an interpreter with the pinned helper dependencies in [`requirements-mirepnet-preprocess.txt`](requirements-mirepnet-preprocess.txt). It also needs a compatible PyTorch install. The helper validates NumPy 1.24.4, SciPy 1.11.4, and MNE 1.6.1. Its default is the current interpreter, which fails this check in the main reference environment. Launch MIRepNet training at nice level 10 or higher with `nice -n 10`.

The expected source layout and manifest fields are described in [reproducibility and data preparation](docs/reproducibility.md). Do not put data, model weights, or generated runs in this checkout.

## Inspect and run

From the repository root, first check configuration, then inspect a selected plan. Subject numbers are one-based. The example commands do not train. The full data-free unit suite includes a synthetic mock training-chain check and an import-only test for all six model adapters. It does not launch a real experiment or require datasets, checkpoints, or the montage matrix.

```bash
python -B -m experiments env
python -B -m experiments check
python -B -m experiments list --method wcc_p --dataset BNCI2014001-4
python -B -m experiments plan --method wcc_p --dataset BNCI2014001-4 --key neurogpt_eegnet --subject 1 --seed 666
python -B -m unittest discover -s tests
```

Training requires CUDA, the external data and checkpoint paths above, and a named tmux session. Use a unique run ID and log file. The following is an example command template for the NeuroGPT–EEGNet pair. It starts a training run when executed.

```bash
run_id="wcc_p_$(date +%Y%m%d_%H%M%S)"
project_root=$PWD
python_path=$(command -v python)
log_path="$BSC_ARTIFACT_ROOT/logs/$run_id.log"
mkdir -p "$BSC_ARTIFACT_ROOT/logs"
tmux new-session -d -s "$run_id" \
  "cd '$project_root' && '$python_path' -B -u -m experiments train \
   --method wcc_p --dataset BNCI2014001-4 --key neurogpt_eegnet \
   --subject 1 --seed 666 --run-id $run_id --confirm-train \
   > '$log_path' 2>&1"
```

Use the interpreter associated with the recorded main environment. Keep the generated run directory and log outside the source checkout. For an MIRepNet teacher key, set `MIREPNET_PYTHON` as described above and invoke the training interpreter as `nice -n 10` inside the tmux command. The NeuroGPT example above does not require the MIRepNet helper.

## Scope of retained source

Only the three teacher backbones MIRepNet, CBraMod, and NeuroGPT and the student backbones IFNet, EEGNet, and ADFCNN are included. Other methods, data, checkpoints, caches, and archived experiments are omitted. The active configuration directory contains only the five methods listed above.

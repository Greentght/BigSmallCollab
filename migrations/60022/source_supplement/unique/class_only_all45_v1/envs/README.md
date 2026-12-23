# Conda environments

Each model runs in its **own** conda env (their pinned deps conflict — e.g.
MIRepNet's numpy/mne pins vs LaBraM's timm==0.4.12 + tensorboardX). The framework
never imports two models at once; the cross-env hub talks through cached
artifacts (`results/artifacts/`), so the envs never need to coexist in one process.

| env | covers (adapters) | provenance |
|---|---|---|
| `mirepnet` | ifnet, eegnet, adfcnn, mirepnet | existing MIRepNet env (`conda activate mirepnet`) |
| `cbramod`  | cbramod, codebrain | existing CBraMod env |
| `labram`   | labram | **cloned from `cbramod`** + `pip install timm==0.4.12` |
| `universal_brain` | universal_brain | cloned from `neuralbench`; Python 3.12.11, torch 2.6.0+cu124, universal-brain 0.1.1, neuralbench/neuraltrain/neuralset 0.5.0 |

Recreate the `labram` env:

```bash
conda create -y -n labram --clone cbramod
conda run -n labram pip install timm==0.4.12
```

Pretrained weights are resolved via `config.weight_path()` under `/data1/llx/pre_weight/` (override
with `MIREPNET_WEIGHT` / `CBRAMOD_WEIGHT` / `LABRAM_WEIGHT` / `CODEBRAIN_WEIGHT`).
Vendored deps the framework adds on top of a base EEG env: `pyyaml`, `scipy`,
`scikit-learn` (already present in all three envs).

The dedicated Universal Brain environment is
`/home/lixinli/anaconda3/envs/universal_brain`. It was cloned with
`conda create -n universal_brain --clone neuralbench`; the official package is
installed from `/data1/llx/BigSmallcollab/cache/upstream/universal-brain`.
Keep that reference read-only. The single canonical base release lives at
`/data1/llx/pre_weight/universal_brain/base/` (`config.json`, `model.safetensors`),
overridden by `UNIVERSAL_BRAIN_WEIGHT` pointing to a directory.
See [AP-FT protocol and verification](../docs/universal_brain_apft.md).

CodeBrain's official `SGConv.py` also needs `opt_einsum==3.4.0`. Keep it isolated
from the shared conda environment by installing it into the repository target
and adding that target to `PYTHONPATH` when running the standalone reproduction:

```bash
python -m pip install --target .deps/codebrain opt_einsum==3.4.0
export PYTHONPATH=.deps/codebrain:$PWD
```

See [`docs/codebrain_reproduction.md`](../docs/codebrain_reproduction.md) for
the model source/checkpoint revisions, fixed run protocol, and commands.

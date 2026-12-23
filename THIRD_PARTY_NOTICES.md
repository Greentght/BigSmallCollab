# Third-party components and licensing boundary

No project-wide license has been selected for this candidate. No permission to redistribute is implied. Do not add an SPDX license identifier or label the candidate as permissively licensed without an explicit rights review.

This candidate does not bundle training data or pretrained checkpoint weights. Data-provider terms, model checkpoint terms, and source-code terms are separate.

| Component | Included implementation | Upstream reference | License and attribution |
|---|---|---|---|
| MIRepNet | `models/mirepnet/` | [official repository](https://github.com/staraink/MIRepNet), [paper](https://arxiv.org/abs/2507.20254) | Upstream MIT text is retained in `models/mirepnet/LICENSE`. Confirm the copied revision and additional files before release. |
| CBraMod | `models/cbramod/` | [official repository](https://github.com/wjq-learning/CBraMod), [paper](https://arxiv.org/abs/2412.07236) | Upstream MIT text is retained in `models/cbramod/LICENSE`. Confirm the copied revision and additional files before release. |
| NeuroGPT | `models/neurogpt/` | [official repository](https://github.com/wenhui0206/NeuroGPT), [paper](https://arxiv.org/abs/2311.03764) | Upstream GPL-3.0 text is retained in `models/neurogpt/LICENSE`. Review obligations for this component before distributing the combined candidate. |
| IFNet | `models/ifnet/` | [official repository](https://github.com/Jiaheng-Wang/IFNet), [paper DOI](https://doi.org/10.1109/TNSRE.2023.3257319) | Upstream MIT text is retained in `models/ifnet/LICENSE`. Confirm the copied revision and additional files before release. |
| EEGNet | `models/eegnet/` | Lawhern et al., “EEGNet: a compact convolutional neural network for EEG-based brain-computer interfaces,” [paper DOI](https://doi.org/10.1088/1741-2552/aace8c) | Local implementation source attribution and license are not recorded in the source metadata. Resolve before redistribution. |
| ADFCNN | `models/adfcnn/` | The model source and publication attribution are not recorded in the copied source metadata. | Resolve source, citation, and license before redistribution. |

The MIRepNet helper files `lora.py` and `mmd.py` are excluded because the active adapter does not import them. The NeuroGPT `tMatrix_value.npy` montage file and all pretrained weights are not included. The upstream README does not provide a direct matrix download link, and no separate matrix redistribution terms are recorded here. Confirm provenance and permissions with the model provider before redistribution. Python dependency licenses remain those of their respective projects. This notice is not a substitute for checking exact copied revisions or separately licensed model files.

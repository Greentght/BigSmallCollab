# EEG-FM-Compass P300 / SSVEP sources

The independent reader in `data/p300_ssvep_source.py` supplies broadband
BNCI2014008, BNCI2014009 and Nakanishi2015 (benchmark alias `Dial`). It does
not alter the existing MI readers. These sources use the MOABB paradigms in
the read-only reference checkout `/home/lixinli/EEG-FM-Benchmark` at commit
`680b12b7678e86a6b33a4fff94076db936c1656b`:

- P300: `P300(fmin=0.1, fmax=75)`; Target=0, NonTarget=1.
- SSVEP: `FilterBankSSVEP(filters=[[1, 70]], baseline=None)`; string labels
  sorted lexicographically, mapped to 0–11. Squeeze only a singleton final
  filter axis; record original and canonical shapes.

All native sessions are retained. Each source has `X.npy`, `y.npy`,
`labels.npy`, identical `trials.csv` / `meta.csv`, `manifest.json`,
`verification.json` and original MAT files under `raw/mne_data/`, in
`/data1/llx/<dataset>/wide_fre_band/`. Arrays use the existing 001 source's
dtype (float64), native 256 Hz, and MOABB microvolt units. The native data's
acquisition filters remain part of its history: applying a broadband export
filter cannot restore frequencies removed during acquisition.

## Dependency isolation and resources

Use `/home/lixinli/anaconda3/envs/cbramod/bin/python` without changing that
environment. The following exact install command creates the external overlay:

```sh
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  nice -n 10 /home/lixinli/anaconda3/envs/cbramod/bin/python -B -m pip install \
  --target /data1/llx/BigSmallcollab/cache/moabb_overlay --no-deps --no-cache-dir \
  moabb==1.2.0 pyriemann==0.7 mne-bids==0.16.0 memory-profiler==0.61.0 \
  scikit-learn==1.5.2 seaborn==0.12.2
```

MOABB 1.2.0 supports NumPy 1.x; base NumPy 1.26.4, SciPy 1.15.3 and MNE
1.11.0 are reused. The overlay pins scikit-learn to satisfy MOABB's `<1.6`
constraint (base scikit-learn is 1.7.2). Import and real export/baseline checks
exercise the compiled libraries. New MOABB 1.4.3 requires NumPy 2.x, so that
release is unsuitable for this existing PyTorch 2.1 environment.

Every invocation below uses CPU only, one numerical thread per process, no
data-loader workers, one preprocessing worker, and niceness 10. Entry points
also enforce these settings before numerical imports. The source manifests
record actual threadpool and PyTorch intra/inter-op counts. All caches,
temporary arrays, MNE configuration and dependency downloads are external.

```sh
export PYTHONPATH=/data1/llx/BigSmallcollab/cache/moabb_overlay
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
nice -n 10 /home/lixinli/anaconda3/envs/cbramod/bin/python -B -m \
  experiments.finetune.export_p300_ssvep_wideband --direct
nice -n 10 /home/lixinli/anaconda3/envs/cbramod/bin/python -B -m \
  experiments.finetune.verify_p300_ssvep_eegfm_parity
nice -n 10 /home/lixinli/anaconda3/envs/cbramod/bin/python -B -m pytest \
  tests/test_p300_ssvep_datasets.py tests/test_experiment_config_loader.py \
  -o cache_dir=/tmp/pytest_cache_p300_ssvep
```

Connectivity was tested via both proxy and direct connections. The original
BNCI URLs are retired; `--direct` uses the official HTTPS mirror
`https://lampx.tugraz.at/~bci/database/` directly. GitHub raw downloads use the
configured proxy, which works on this host where direct GitHub times out.
Both original and resolved URLs are recorded. Downloads use curl with bounded
connection, total and low-speed timeouts and retries. Only complete downloads
replace `.tmp` files. No source EEG samples are altered by URL substitution.

## Explicit compatibility differences

MOABB 1.0.0, 1.2.0 and 1.4.3 use numeric native P300 sessions. The reference
preprocessing filters literal `0train`, which produces zero trials on those
versions. We preserve `session` / `native_session` exactly and record the
benchmark alias `0train` → `0`; `benchmark_session` also exposes that alias.
This is a documented compatibility interpretation, not proof of which
MOABB release the paper used. Session selection happens only in the reader.

BNCI2014009's actual native MAT/MOABB channel order is `Fz, Cz, Pz, Oz, P3,
P4, PO7, PO8, F3, F4, FCz, C3, C4, CP3, CPz, CP4`. The reference script's
hard-coded list names the same electrodes in a different order without
reordering the array. The export, config and channel definitions retain the
verified native order. No channel permutation is introduced into the samples.

MOABB 1.2.0's Nakanishi `subject_list=range(1,10)` omits subject 10. The
exporter includes all ten available subjects by updating the instance's list,
following the [upstream correction](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/ssvep_nakanishi.py).
No installed library or reference file is edited. This change is in the source
manifest and must be considered when comparing with a possible historical
nine-subject cohort.

## Verification and paper comparison

Before returning a source, the reader verifies SHA-256 and byte sizes of every
listed export and raw file, then checks array/metadata/config identities,
finite samples, class IDs and unique trial identities. Completed exports are
verified and reused without rewriting; a failed verification never triggers
silent regeneration. New writes use `.tmp` + `os.replace`; `manifest.json`
is written last as the completion marker. A partial first export can resume
using retained raw files. Concurrent exporters for the same dataset are not
supported; run one exporter at a time.

LOSO holds out one subject. Few-shot takes the first
`max(1, int(class_count * fraction))` chronological trials separately for each
subject/class. Fractions are 5%, 10% and 80%, respectively. The verifier
compares every mask against the exact reference functions before fitting.

The verifier executes the unmodified reference Xdawn_LDA and TRCA model code,
reference preprocessing and reference metrics, loaded read-only by path. Only
the preprocessor class definition is compiled from its AST, with the exact
reference parent, avoiding collisions between the two projects' `utils` and
`models` packages. It does not write into the reference checkout or save models.

The primary preset is the model-specific preprocessing default: Xdawn uses
250 Hz, 1–24 Hz, 1 s, CAR; TRCA uses 250 Hz, 8–40 Hz, no crop or normalization.
Xdawn's reference loader defaults to `sfreq=250` because EEGData has no `.fs`;
that behavior is retained. TRCA uses one component. The upstream CLI has
different preprocessing defaults (200 Hz, 0.3–75 Hz, notch 60 Hz, 5 s repeated
padding, no normalization). `--preset cli` is an explicitly separate diagnostic
and is never substituted into the primary result based on its test score.
The local reference publishes MI configs only; it does not establish the exact
P300/SSVEP commands behind the paper's numbers.

Reports go through `experiments.storage.require_report_output` to the real
checkout directory `results/p300_ssvep_dataset_repro_v1/` and remain unstaged.
`report.md`, `summary.csv` and `summary.json` include the paper targets
(Tables 2/3), observed balanced accuracy, deltas, shapes, distributions,
source/reference hashes and resolved preprocessing. Small progress JSON files
retain fold predictions and provenance without weights. Subject means are
equally weighted; deterministic ML is executed once, without claiming three
independent stochastic repetitions. Differences above one percentage point
are reported as numerical parity failures with limitations and alternative
explanations; no test-score tuning is performed.

The final summary keeps fold metrics and SHA-256 references to companion
prediction reports. Its merger independently recomputes each fold's balanced
accuracy and the equal-weight subject mean, verifies prediction counts and
source identities, and rejects conflicting records. This keeps summary.json
compact while retaining all predictions for audit without refitting.

The fixed cohort diagnostic is `experiments.finetune.diagnose_ssvep_legacy_cohort`.
It uses the original MOABB 1.2.0 list (subjects 1–9), the same ten-subject
verified source, and the unchanged reference TRCA defaults. It creates no new
dataset or weights. After the primary verifier completes, invoke it with
`--merge-only` to add its separately identified evidence and complete
all-session class distributions to the compact reports. Its first invocation
without that flag computes the diagnostic and saves
`ssvep_legacy9_diagnostic.json`. The cohort choice follows source provenance,
not test performance. On these balanced splits, the paper's rounded
94.07% / 98.77% fit the nine-subject 1620 / 324 trial grids, whereas the
ten-subject 1800 / 360 grids cannot yield those rounded values. This arithmetic
is evidence about cohort compatibility, not by itself proof of the paper's run.
Optional `--preset cli` and `--preset source_only` diagnostics also report the
reference CLI preprocessing and direct native MOABB epochs, respectively.
They are explicitly post-hoc provenance checks, retain their own predictions
and resolved settings, and do not replace the primary model-default comparison.

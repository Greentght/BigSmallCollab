# Agent Instructions

## Data and model storage

- For all future experiments, use broadband source data. For BNCI2014001,
  BNCI2014004 and BNCI2015001, use `/data1/llx/<dataset-name>/wide_fre_band/`;
  BNCI2014001-4 shares the BNCI2014001 source. If another dataset has no verified
  broadband source, establish one before running the experiment and record its
  source and preprocessing. Preserve existing data and historical results.
- User requirement: never save datasets, raw EEG downloads, preprocessing caches,
  teacher targets, model weights, or training checkpoints inside this checkout.
- Shared datasets belong in `/data1/llx/<dataset-name>/` and must be reusable
  across projects. Preserve existing versions; put new source variants in
  clearly named subdirectories, such as
  `/data1/llx/BNCI2014001/broadband_0p1_75hz/` for all-session broadband NPYs.
- Project-specific inputs, caches, teacher targets, training artifacts and checkpoints
  belong under `/data1/llx/BigSmallcollab/`, with `cache`, `results`, `weights`,
  `git_lfs` and `migrations` subdirectories. Do not create another top-level
  `data_cache` or scattered `BigSmallCollab_*` directories.
- Existing datasets in `/data1/llx/BNCI*` and pretrained weights in
  `/data1/llx/pre_weight` remain valid inputs.
- Keep one canonical copy of official pretrained weights in
  `/data1/llx/pre_weight/`. Do not duplicate them for each project or run.
- The user plans further distillation. Preserve the current refreshed-source
  001/001-4/004/5001 teacher checkpoints, teacher targets, student weights and
  feature projectors until their reuse or retirement is explicitly decided.
  A projector being unused for classification inference does not authorize
  deleting it when continued training or feature analysis may need it.
- Minimize retained training artifacts: do not keep every completed fold's
  student weights, feature projectors, or optimizer/RNG resume checkpoints
  permanently. Resume checkpoints are temporary during training. Fine-tuned
  teachers are temporary inputs when a planned KD run still needs its targets.
  Keep small metrics, predictions, configuration and provenance for reporting;
  retain model-input and teacher-target caches only for planned reuse.
- Before pruning existing trained-model files, make completed-result readers
  accept the retained metrics and provenance without requiring pruned model
  files; pruning must not silently trigger retraining. Inspect dependencies and
  ongoing processes before deleting existing artifacts.
- Completed 001 LOSO folds retain a small `completed_state.pt` with provenance
  and terminal RNG; their full `training_state.pt` is temporary and is removed
  after completion. Do not remove the small completion record or silently
  retrain a completed fold when a required identity record is missing.
- All physical model-input, Hub and teacher-target caches belong under the
  external `cache/` tree. Historical external path aliases may point there;
  never create checkout-local cache aliases. CodeBrain experiment artifacts
  and its project pretrained weight are retired by user authorization; retain
  its text result archive, not new copies of those models.
- User-facing result reports (Excel, CSV and JSON summaries) belong in the
  checkout's real `results/` directory, not `/data1/llx`. This is the user's
  latest storage requirement. Do not use a symlink to external storage for
  reports. Use `experiments.storage.REPORTS_ROOT` and `require_report_output`
  for report exports; generated reports remain unstaged by default.
- Use `experiments.storage` to resolve historical artifact paths and enforce
  external training output paths. Do not recreate checkout-local data or model
  artifact directories or symlinks to them. The report directory above is the
  explicit exception. Keep source code, configs and documentation in Git.

## GPU scheduling

- Before starting an experiment, check GPU memory usage first. When GPUs have
  sufficient free memory for the new run, launch directly on a suitable GPU,
  preferring the most free memory. Do not require an idle GPU, low compute
  utilization, or fewer than three processes in this case; 100% compute
  utilization alone must not block sharing.
- If GPU memory is full or insufficient, use GPUs with fewer than three
  existing compute processes as the fallback selection preference, and launch
  when sufficient memory becomes available. Process count does not create
  memory capacity; do not knowingly launch a run that cannot fit.
- This user-approved memory-first policy supersedes idle-only queue defaults
  for new experiments. Record the selected GPU, available memory and sharing
  policy in run/queue provenance. Preserve unrelated running jobs and their
  resource settings.

## GPU dispatch

- User GPU dispatch policy (2026-11-30): inspect GPU compute utilization first.
  Prefer GPUs below 100% utilization; their process count is not a hard gate.
  For GPUs at 100%, dispatch only when compute processes plus pending CUDA
  reservations are fewer than 3. Keep the one-thread CPU budget, shared limit
  of 10 training workers and 8 GiB free-memory guard. Wait for a just-assigned
  worker to register CUDA before assigning that GPU again.
- For the active AT and teacher-direction few-shot queues, use
  `python -B -m experiments.bidir.launch_gpu_dispatch --queue at` or
  `--queue teacher`. Resource policy and dispatch decisions are recorded
  separately from frozen training identities; see `docs/gpu_dispatch_policy.md`.

## Final DML-DS and AT parameters

- Use `configs/experiments/fewshot_dml_ds_final.yaml` as the sole published
  training recipe for final DML-DS and DML-DS+AT results. Each dataset/model
  pair/method has one active parameter entry. Accepted completed selections
  replace that entry; search history and scores stay in external artifacts or
  `results/`, never in parameter YAML.
- Use `experiments.bidir.final_dml_reproduce` for training and
  `experiments.bidir.report_dml_at_inventory` for the final workbook. Verify
  the same entry hash against actual resolved training values and retained
  predictions. Never relabel old AT results after changing its DML-DS recipe.
  Preserve initial CE baselines and leave unavailable matched results blank.
- Keep historical numerical RNG implementations explicit in the recipe;
  changing learning rates alone does not make different initialization or
  preprocessing protocols equivalent. See `docs/final_dml_parameters.md`.

## Fixed method parameters and shared protocol (2026-12-03)

- Each method owns one fixed parameter entry for each dataset/model or
  teacher-student pair. CE, DML-DS, DML-DS+AT and CAM-CE reference their own
  entries; a method must not silently inherit another method's active recipe.
  Method-specific distillation, auxiliary-head and attention parameters belong
  in that method's entry. YAML stores parameters only; scores, searches, run
  identities and source evidence belong in `results/`.
- New method comparisons share fixed initialization, independent model RNG
  streams, preprocessing and splits. Use
  `configs/protocols/fewshot_fixed.yaml` and `experiments.bidir.fixed_fewshot`.
  Adding an auxiliary head or changing the peer model must not change the
  original model's initialization or dropout stream. Isolate head initialization
  and preserve CPU and current-device CUDA generators.
- CAM-CE uses `configs/methods/cam_ce.yaml`, indexed by dataset and model pair.
  Its optimizer values may start from CE but are stored independently. Its
  training and reporting entry points are `experiments.bidir.queue_cam_ce` and
  `experiments.bidir.report_cam_ce`. See `docs/cam_ce_fixed_parameters.md`.
- Reuse existing CE records only with verified matching parameters and protocol.
  Keep historical numerical implementations and their results traceable; a
  historical RNG/preprocessing recipe is not a matched new-protocol reference.
  Do not relabel historical results, change baseline sources by score, or rerun
  CE merely because a different method has its own parameters. The existing
  legacy DML reproduction recipe remains the identity of its historical runs.

## Mechanism-driven collaboration and module ablations (2026-12-04)

- Current standalone request: use the user-selected current CE as the unique
  control and run CE+DML, CE+DS, CE+AT and CE+CAM separately. Do not submit
  stacked-module conditions in this round. Keep the per-model native CE batch
  and update counts. `ce_rng_replay` preserves retained anchor initialization
  and replays each model's historical CUDA positions independently of the new
  peer and auxiliary head; record the native-forward parity evidence.
  Use `configs/methods/standalone_ce_ablation.yaml` and
  `experiments.bidir.queue_standalone_modules`; results and diagnostics go to
  `results/standalone_ce_modules_100_v1/`. Prior CAM batch-8 results must not be
  relabeled as matches to the newly selected CE batch-16/32 recipe.
- Prioritize ablations of DML, DS, AT and CAM before extending the architecture.
  Establish each module's individual contribution and its incremental effect
  on the proposed minimal combination. Do not assume all modules belong in
  the final method. Prefer the simplest combination supported by reproducible
  evidence; report negative and inconclusive results.
- Define the modules by their actual computation: DML is detached bidirectional
  prediction KL, DS is intermediate-head label CE, AT is the implemented
  feature-attention transfer, and current CAM-CE is a terminal temporal
  pointwise linear readout plus time averaging and label CE. Distinguish module
  addition from changing the base model, loss scale, optimization or inference.
- For causal module ablations, freeze the same dataset source, preprocessing,
  calibration/test split, model initialization, model/head RNG streams,
  optimizer recipe, batch/update schedule, training budget and seed set within
  a comparison family. Switch only the declared module terms and required
  parameters. Independently tuned method results are performance comparisons,
  not evidence that an individual module caused the difference. Ablation
  variants own explicit fixed entries under the existing parameter rules.
- Audit existing records before scheduling ablations. Reuse completed CE and
  module results only after verifying the required identity and predictions.
  Preserve mismatched historical results with their actual protocols and
  provenance. Do not relabel them or silently regenerate matched baselines.
- Before proposing a new module or paper adaptation, provide a concise,
  reviewable research rationale: observed failure in large/small-model
  collaboration -> falsifiable mechanism hypothesis -> exact operation,
  direction, feature location and loss -> predicted observable effect ->
  minimal controls and alternative explanations -> retention/removal criteria.
  Start from a diagnosed collaboration problem, rather than adding a module
  because it is available or increased a previously inspected test score.
- Explain why the mechanism needs large/small-model interaction. Auxiliary
  supervision that helps an independently trained model is evidence for a
  single-model training benefit, not by itself evidence of useful collaboration
  or transferred knowledge. Separate self-supervision/label supervision gains
  from gains requiring the peer. Do not presume the larger model is the better
  teacher on every dataset, class or trial.
- Connect each hypothesis to measurable diagnostics and a discriminating
  control. Examples include complementary errors and directional KL for DML;
  intermediate class information and auxiliary/main gradients for DS; meaningful
  coordinate alignment and the transferred signal for AT; and GAP/readout,
  additional-head and loss-scale controls for CAM. Account for parameter count,
  extra computation, dropout placement and gradient clipping where relevant.
  Heatmaps, attention plots and correlations alone do not establish a causal
  mechanism. Describe a linear pointwise readout followed by averaging as the
  mathematically equivalent average-feature linear classifier; do not claim
  validated temporal localization without evidence.
- Design controls and decision criteria before inspecting final test results.
  Fit diagnostics/probes and make tuning/selection decisions using calibration
  data and its internal validation only; the outer test is for final evaluation
  and clearly marked post-hoc description. Report teacher and student separately,
  paired subject differences after seed averaging, uncertainty, stability across
  subjects/seeds and compute cost. Explain unsupported mechanism claims and
  remaining alternatives explicitly.
- Keep the experiment plan, concise rationale, controls, diagnostics and
  retain/remove/inconclusive decisions traceable. Source design documentation
  belongs in `docs/`; executed plans, evidence, outcomes and source identities
  belong in `results/`. A positive standalone auxiliary-head result does not
  authorize retaining DS, DML, AT and CAM together without incremental evidence.

## Git publishing

- After completing a project change, commit it and push it to `origin/master`.
- Push each completed solution or experiment improvement promptly, rather than leaving it only in the local checkout.
- Before staging, review `git status` and stage only files related to the completed change. Leave generated results, caches, datasets, and unrelated work unstaged unless they are explicitly part of the requested change.
- Verify that the push succeeded. If a push is blocked or rejected, report which commit remains unpushed and why.

## Result-summary Excel format

- Use `docs/loso_distillation_accuracy_3seed_colored.xlsx` as the visual and structural reference when creating comparable result-summary workbooks. Adapt sheet names, model groups, metric columns, and notes to the actual experiment; never copy values or claim an aggregation that the source artifacts do not support.
- For a model-comparison sheet, use a consistent table with `student` and `method` as the first two columns, followed by one column per dataset/task/setting. Put the teacher reference first, then group student models together. Within each student group, list its `none` supervised CE baseline first, followed by the compared methods. Keep model and method names stable across sheets.
- Store percentage metrics on a 0–100 scale and display two decimal places. State the metric explicitly (for example, Accuracy (%) or Balanced Accuracy (%)); do not label one metric as another. Include concise notes for the aggregation, seeds/folds, baseline definitions, and method details. For the referenced three-seed LOSO summary, the stated aggregation is an equal-weight mean over LOSO subjects within each seed, then the mean over seeds 666, 667, and 668. For other experiments, report their actual aggregation and seed/fold set instead of assuming these values.
- Match each method result to the teacher and the `none` baseline of that same student architecture, for the same dataset/task, metric, and evaluation protocol. Color method-result cells using strict `>` comparisons against those two matched reference scores:
  - Red fill `#FFC7CE`: the method score is greater than both the teacher score and the matched small-model `none` score.
  - Green fill `#C6EFCE`: the method score is greater than the teacher score but is not greater than the matched small-model `none` score.
  - Yellow fill `#FFF2CC`: the method score is greater than the matched small-model `none` score but is not greater than the teacher score.
  - No comparison fill: the method score is greater than neither reference, or a valid matched comparison is unavailable. Equality does not count as greater.
- Include a visible legend for the three comparison colors, using the meanings above (in the reference workbook: “大于小模型” = yellow, “大于大模型” = green, “大于二者” = red). Apply comparison fills to method result cells; use a separate, consistent fill to identify the teacher row (reference orange `#FAC090`) and student `none` baseline rows (reference light blue `#93CDDD`).
- Preserve the reference's readable layout: dark navy `#1F4E78` header with bold white text, centered table values, hidden gridlines, a blank spacer before the legend/notes when useful, and left-aligned wrapped footnotes below the table. Adjust merged note ranges and column widths to fit the actual number and length of columns.
- Save user-facing summary workbooks under the checkout's real `results/` directory, following the existing storage policy. Do not stage generated result workbooks unless the user explicitly requests that the workbook itself be versioned.

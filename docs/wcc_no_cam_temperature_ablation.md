# No-CAM WCC-KD: fixed T=1 and T=2 ablation

Observed failure: removing student CAM label CE at T=4 reduced CBraMod–IFNet /
BNCI2014001 native-main and folded accuracy. Hypothesis: sharper teacher class
supervision may better constrain the CAM receiver and shared backbone without
its own hard-label CE. This requires the detached teacher signal; it is distinct
from the independently trained CE+CAM auxiliary-supervision reference.

Run exactly 54 new jobs: no_cam_t1 and no_cam_t2, each subjects 0..8, seeds
666/667/668, 100 epochs. Each explicit entry in
`configs/methods/wcc_no_cam_temp.yaml` must equal the retained no_cam v1 entry
except module.temperature. Keep window_cam_kd, cam_weight=0, kd_weight=.5,
warmup10/ramp10, head offset910007, native batch16/update count, preprocessing,
broadband data and CE RNG replay. The numerical runner remains byte-identical;
a process-local protocol adapter routes each condition into its original no_cam
branch and restores the original import after execution. The teacher continues
its independent CE trajectory, unaffected by the probe or KD gradients.

Reuse CE, CE+CAM, WCC v1 T=4/CAM=1, and no_cam T=4/CAM=0 from verified historical
summaries and retained controls. Recompute metrics from ordered predictions,
verify hashes, initialization/parity evidence, source/split identities and all
27 subject/seed records. No baseline or extra parity training is authorized.
For every new job require exact teacher predictions and delta CE=0, literal
folded-vs-average max logit error <1e-4 and zero differing predictions, native
module types, no hooks, no added inference parameters/FLOPs.

Predeclare comparisons for both new conditions and both main/folded endpoints:
versus CE native main, CE+CAM matched endpoint, WCC v1 matched endpoint, and
no_cam T=4 matched endpoint. Average seeds within each subject, then calculate
nine paired differences, mean, unadjusted 95% t-CI with df8 and critical value
2.306004, pos/zero/neg, and every subject delta. A mean at or above a comparator
is a descriptive rescue; lower CI>0 supports improvement, upper CI<0 supports
degradation, otherwise inconclusive. Report every arm and endpoint, do not
select a temperature on the outer test, and do not treat a CI crossing zero as
equivalence. Independent validation remains necessary before adopting a recipe.

Diagnostics at epochs10/20/50/100 use one calibration training batch per run:
KD/shuffled loss, mean entropy gate, main/KD gradient cosine and norm ratio;
retain epoch1 and teacher-probe accuracy too. The implementation keeps the T²
factor and a T=1 gate. Changing T can change effective gradients even with fixed
KD weight. Thus a score change alone does not isolate sharper targets from
optimization/gradient-clipping effects. Four feature-coordinate bins are not
validated temporal localization; linear CAM plus averaging is the equivalent
average-feature classifier. Main and folded conclusions may differ.

The reporting script is written and checked before dispatch. Launch using the
retained PyTorch2.1.0+cu118 interpreter:

```
python -u -B -m experiments.bidir.queue_wcc_no_cam_temp --workers 4 --poll-seconds 10
```

The queue shares the existing cross-queue lock and ten-worker budget, uses the
utilization-first GPU policy, an 8GiB free-memory guard and pending-CUDA
registration protection. Workers run at nice10 with every specified numerical
backend limited to one thread, PyTorch intra/inter-op threads1 and DataLoader
workers0. Unrelated jobs remain untouched. All per-run artifacts, temporary
resume checkpoints and dispatch logs go under external
`/data1/llx/BigSmallcollab/results/bidir/wcc_no_cam_temp_v1/`; successful jobs
remove only their own temporary resume state. Reports are published only after
all54 validate, in the real checkout directory
`results/wcc_no_cam_temp_100_v1/{summary.json,summary.csv,report.md}`, unstaged.

The initial launch mistakenly applied nice10 to the controller as well as each
worker, producing effective worker nice19 for the first eight jobs. The owned
controller was paused and replaced at nice0; existing workers finished
naturally and no completed job was rerun. Subsequent workers use effective
nice10. `wcc_no_cam_temp_resource_audit` records this deviation and appends it
to final reports without changing frozen training files or identities. Its
separate external priority audit policy hashes the reporting wrapper; the
actual dispatch evidence and restart record are retained externally.

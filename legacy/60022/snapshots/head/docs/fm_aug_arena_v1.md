# 3-Route Large-Model EEG Data Augmentation Arena (`fm_aug_arena_v1`)

Head-to-head falsification arena testing three genuinely Large-Model-driven EEG data augmentation routes on `seed 666` across `IFNet/001`, `EEGNet/001`, and `ADFCNN/004` (100% student-architecture-agnostic, zero hooks, zero extra inference params/FLOPs). Every route is evaluated directly against its exact matched no-teacher control:

1. **Route 1 (`r1_fm_hard_aug`) vs `c1_rand_aug` & `c1_blind_hard_aug`**: Teacher-invariant safety filtering (`top 50% lowest Teacher KL at T=4`) followed by online hardest-for-student selection (`argmax Student CE`), trained with ground-truth hard label `y`.
2. **Route 2 (`r2_mae_recon`) vs `c2_mask_zero`**: Pretrained 27k-hour `CBraMod` masked EEG patch reconstruction (25% random channel-patch mask at pretrained operating RMS `0.1`, FFT resampled `200 Hz <-> 250 Hz`, smooth boundary crossfade) vs exact same masks zeroed out.
3. **Route 3 (`r3_fm_mixup`) vs `c3_lin_mixup`**: Fine-tuned `CBraMod` soft-relabeled cross-trial `Beta(0.4, 0.4)` Mixup (`T=4` entropy-gated KL) vs exact same mixed trials with linear hard labels.

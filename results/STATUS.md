# Experiment status

Snapshot: 2026-12-12T21:37:38.306208+09:00 (Asia/Seoul).

## Active official Square / Can factorial study

Full200 uses the unmodified official dataset loader on all 200 intact episodes. Each task has all 16 combinations of phase budgets 200/20. Reduced conditions filter phase windows. Every condition uses 500 epochs and batch 256; Square has 56,500 updates and Can has 43,000, matched within each task. Can starts after all Square training jobs finish. Models use absolute actions and official normalization formulas; reduced-condition normalization sees admitted frames only. Rollouts run separately on GPU4 only, with DDPM100, 50 paired test seeds and horizon 400.

| Condition | Nominal budget (reach, grasp, transport, place) | Effective demos | Training | Updates | Evaluation | Success |
|---|---|---|---|---:|---|---:|
| square_full200 | (200, 200, 200, 200) | (200, 200, 200, 200) | completed | 56500/56500 | completed | 98.0% |
| square_place20 | (200, 200, 200, 20) | (200, 200, 200, 20) | completed | 56500/56500 | completed | 68.0% |
| square_transport20 | (200, 200, 20, 200) | (200, 200, 20, 200) | completed | 56500/56500 | completed | 88.0% |
| square_grasp20 | (200, 20, 200, 200) | (200, 20, 200, 200) | completed | 56500/56500 | completed | 68.0% |
| square_reach20 | (20, 200, 200, 200) | (20, 200, 200, 200) | completed | 56500/56500 | completed | 84.0% |
| square_budget_200_200_20_20 | (200, 200, 20, 20) | (200, 200, 20, 20) | completed | 56500/56500 | completed | 68.0% |
| square_budget_200_20_200_20 | (200, 20, 200, 20) | (200, 20, 39, 20) | completed | 56500/56500 | completed | 72.0% |
| square_budget_200_20_20_200 | (200, 20, 20, 200) | (200, 20, 20, 200) | completed | 56500/56500 | completed | 76.0% |
| square_budget_20_200_200_20 | (20, 200, 200, 20) | (20, 200, 200, 20) | completed | 56500/56500 | completed | 58.0% |
| square_budget_20_200_20_200 | (20, 200, 20, 200) | (20, 200, 20, 200) | completed | 56500/56500 | completed | 72.0% |
| square_budget_20_20_200_200 | (20, 20, 200, 200) | (20, 20, 200, 200) | completed | 56500/56500 | completed | 70.0% |
| square_budget_200_20_20_20 | (200, 20, 20, 20) | (200, 20, 20, 20) | completed | 56500/56500 | completed | 74.0% |
| square_budget_20_200_20_20 | (20, 200, 20, 20) | (20, 200, 20, 20) | completed | 56500/56500 | completed | 62.0% |
| square_budget_20_20_200_20 | (20, 20, 200, 20) | (20, 20, 39, 20) | completed | 56500/56500 | completed | 68.0% |
| square_budget_20_20_20_200 | (20, 20, 20, 200) | (20, 20, 20, 200) | completed | 56500/56500 | completed | 70.0% |
| square_budget_20_20_20_20 | (20, 20, 20, 20) | (20, 20, 20, 20) | completed | 56500/56500 | completed | 64.0% |
| can_full200 | (200, 200, 200, 200) | (200, 200, 200, 200) | completed | 43000/43000 | completed | 98.0% |
| can_place20 | (200, 200, 200, 20) | (200, 200, 200, 20) | completed | 43000/43000 | completed | 98.0% |
| can_transport20 | (200, 200, 20, 200) | (200, 200, 20, 200) | completed | 43000/43000 | completed | 100.0% |
| can_grasp20 | (200, 20, 200, 200) | (200, 20, 200, 200) | completed | 43000/43000 | completed | 86.0% |
| can_reach20 | (20, 200, 200, 200) | (20, 200, 200, 200) | completed | 43000/43000 | completed | 94.0% |
| can_budget_200_200_20_20 | (200, 200, 20, 20) | (200, 200, 20, 20) | completed | 43000/43000 | completed | 98.0% |
| can_budget_200_20_200_20 | (200, 20, 200, 20) | (200, 20, 198, 20) | completed | 43000/43000 | completed | 90.0% |
| can_budget_200_20_20_200 | (200, 20, 20, 200) | (200, 20, 20, 200) | completed | 43000/43000 | completed | 88.0% |
| can_budget_20_200_200_20 | (20, 200, 200, 20) | (20, 200, 200, 20) | completed | 43000/43000 | completed | 92.0% |
| can_budget_20_200_20_200 | (20, 200, 20, 200) | (20, 200, 20, 200) | completed | 43000/43000 | completed | 94.0% |
| can_budget_20_20_200_200 | (20, 20, 200, 200) | (20, 20, 200, 200) | completed | 43000/43000 | completed | 72.0% |
| can_budget_200_20_20_20 | (200, 20, 20, 20) | (200, 20, 20, 20) | completed | 43000/43000 | completed | 88.0% |
| can_budget_20_200_20_20 | (20, 200, 20, 20) | (20, 200, 20, 20) | completed | 43000/43000 | completed | 98.0% |
| can_budget_20_20_200_20 | (20, 20, 200, 20) | (20, 20, 198, 20) | completed | 43000/43000 | completed | 74.0% |
| can_budget_20_20_20_200 | (20, 20, 20, 200) | (20, 20, 20, 200) | completed | 43000/43000 | completed | 68.0% |
| can_budget_20_20_20_20 | (20, 20, 20, 20) | (20, 20, 20, 20) | completed | 43000/43000 | completed | 66.0% |

Official pretrained Square baseline: **completed**; DDPM100, 50 test episodes. Measured success: 96.0%. [Provenance and status](official_baseline.json). Published checkpoint selection score 1.000 is separate from this evaluation.

**Legacy sweep stopped at the user's request. Its checkpoints were deleted; the active baseline uses an official pretrained Square-PH checkpoint. The tables below preserve historical results.**

Low-dimensional pilot; not a vision-only result or a demonstration of reduced operator time.

Official robomimic commit: `d309eaecc18acf4152a830a895a6984b8ac71b05`. Simulator: robosuite 1.5.1, MuJoCo 3.2.3. PyTorch 2.0.0+cu118. Selection seed=0; optimization seed=0. Pilot: 50 epochs × 100 updates. Convergence follow-up: 200 epochs × 100 updates. Batch size 64. Unified DDIM sampler (10 denoising steps); previous DDPM-100 evaluations are archived separately.

Historical sweep (stopped): training GPUs 0–3, evaluation GPUs 4–5. Pilot: Full-100, interaction-heavy, transport-heavy, Uniform-10. Convergence follow-up also adds motion-heavy and reach-heavy. Separate evaluation uses 20 paired reset seeds (100000–100019), horizon 400. This is a small pilot; report uncertainty and multiple seeds before drawing conclusions.

## Dataset allocation

| Task | Budget (reach, grasp, transport, place) | Retained frames | Windows | Eligible / rejected |
|---|---|---:|---:|---:|
| can | (100, 100, 100, 100) | 11599 | 9999 | 200 / 0 |
| can | (100, 10, 100, 10) | 7738 | 4699 | 200 / 0 |
| can | (100, 10, 10, 10) | 5289 | 3689 | 200 / 0 |
| can | (10, 100, 10, 100) | 4986 | 1955 | 200 / 0 |
| can | (10, 10, 100, 10) | 3574 | 1975 | 200 / 0 |
| can | (10, 10, 10, 10) | 1125 | 965 | 200 / 0 |
| square | (100, 100, 100, 100) | 15091 | 13491 | 200 / 0 |
| square | (100, 10, 100, 10) | 7078 | 4623 | 200 / 0 |
| square | (100, 10, 10, 10) | 6194 | 4594 | 200 / 0 |
| square | (10, 100, 10, 100) | 9464 | 6424 | 200 / 0 |
| square | (10, 10, 100, 10) | 2335 | 1320 | 200 / 0 |
| square | (10, 10, 10, 10) | 1451 | 1291 | 200 / 0 |

Supported-demo counts and usable action-target frame counts per phase are included in `summary.json`. Nominal phase budgets can overstate effective supervision when a phase is shorter than the sequence horizon.

## Training and evaluation

| Job | State | Last logged epoch | Evaluated episodes | Success |
|---|---|---:|---:|---:|
| can_budget_100_100_100_100_seed0 | completed | 50/50 | 20 | 25.0% (5/20) |
| can_budget_100_100_100_100_seed0_ep200 | completed | 200/200 | 20 | 50.0% (10/20) |
| can_budget_100_10_100_10_seed0_ep200 | cancelled | 188/200 | 0 | cancelled |
| can_budget_100_10_10_10_seed0_ep200 | cancelled | 104/200 | 0 | cancelled |
| can_budget_10_100_10_100_seed0 | completed | 50/50 | 20 | 5.0% (1/20) |
| can_budget_10_100_10_100_seed0_ep200 | completed | 200/200 | 20 | 15.0% (3/20) |
| can_budget_10_10_100_10_seed0 | completed | 50/50 | 20 | 0.0% (0/20) |
| can_budget_10_10_100_10_seed0_ep200 | completed | 200/200 | 20 | 10.0% (2/20) |
| can_budget_10_10_10_10_seed0 | completed | 50/50 | 20 | 15.0% (3/20) |
| can_budget_10_10_10_10_seed0_ep200 | completed | 200/200 | 20 | 5.0% (1/20) |
| square_budget_100_100_100_100_seed0 | completed | 50/50 | 20 | 15.0% (3/20) |
| square_budget_100_100_100_100_seed0_ep200 | completed | 200/200 | 20 | 45.0% (9/20) |
| square_budget_100_10_100_10_seed0_ep200 | cancelled | 185/200 | 0 | cancelled |
| square_budget_100_10_10_10_seed0_ep200 | cancelled | 106/200 | 0 | cancelled |
| square_budget_10_100_10_100_seed0 | completed | 50/50 | 20 | 10.0% (2/20) |
| square_budget_10_100_10_100_seed0_ep200 | completed | 200/200 | 20 | 0.0% (0/20) |
| square_budget_10_10_100_10_seed0 | completed | 50/50 | 20 | 5.0% (1/20) |
| square_budget_10_10_100_10_seed0_ep200 | completed | 200/200 | 13 | stopped partial (0/13) |
| square_budget_10_10_10_10_seed0 | completed | 50/50 | 20 | 10.0% (2/20) |
| square_budget_10_10_10_10_seed0_ep200 | completed | 200/200 | 3 | stopped partial (0/3) |
| square_budget_200_200_200_200_seed0_updates550000 | cancelled | 0/5500 | 0 | cancelled |

## Interpretation

The 5,000-update pilot is a feasibility check. Establish an adequately learned full-data reference before interpreting small differences between allocations. The 20,000-update follow-up repeats the allocations from scratch with a matched schedule; it is not an extension of an already-decayed 50-epoch learning-rate schedule.

With only 20 evaluation rollouts and one training/subset seed, neither similar point estimates nor uniformly poor success establishes equivalence or validates the data-efficiency hypothesis. Square transport-heavy additionally has only 17 source demos with effective transport targets after window filtering.


Success is reported only after the planned evaluation is complete. A logged epoch may still be checkpointing. Retained frames and admissible windows are different budgets; these conditions are not frame-matched.

## Inspect the cuts

- [Can timeline and phase clips](can/index.html)
- [Square timeline and phase clips](square/index.html)

Videos replay source demonstrations, not learned-policy rollouts. The small source-demo audit videos, plots and HTML are committed and viewable after cloning. Training rollout videos and model checkpoints remain outside Git.

Training was initially launched with inline evaluation, then resumed from upstream optimizer / EMA checkpoints with inline evaluation disabled. Resume is not bit-exact because upstream does not save all RNG states. No pre-resume success rate is used.

## Training I/O correction

Active checkpoints now use private NVMe scratch; resume snapshots are saved at epoch 1, every 10 epochs, and the final epoch. Named checkpoint schedules remain unchanged. Final models/configs are copied to persistent `artifacts/checkpoints/` before job completion. Original disk-backed runs are retained.

See `performance_profile.json` for TensorBoard-derived before/after epoch wall times and `gpu_profile.json` for the sampled GPU utilization. Storage migration resumed saved optimizer/scheduler/EMA state; continuation is not bit-exact because upstream omits full RNG state.

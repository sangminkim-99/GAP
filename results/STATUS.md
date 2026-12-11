# Experiment status

Snapshot: 2026-12-11T20:19:32.953485+09:00 (Asia/Seoul).

Low-dimensional pilot; not a vision-only result or a demonstration of reduced operator time.

Official robomimic commit: `d309eaecc18acf4152a830a895a6984b8ac71b05`. Simulator: robosuite 1.5.1, MuJoCo 3.2.3. PyTorch 2.0.0+cu118. Selection seed=0; optimization seed=0. Pilot: 50 epochs × 100 updates. Convergence follow-up: 200 epochs × 100 updates. Batch size 64. Unified DDIM sampler (10 denoising steps); previous DDPM-100 evaluations are archived separately.

Training GPUs: 0–3. Evaluation GPUs: 4–5. Pilot: Full-100, interaction-heavy, transport-heavy, Uniform-10. Convergence follow-up also adds motion-heavy. Separate evaluation uses 20 paired reset seeds (100000–100019), horizon 400. This is a small pilot; report uncertainty and multiple seeds before drawing conclusions.

## Dataset allocation

| Task | Budget (reach, grasp, transport, place) | Retained frames | Windows | Eligible / rejected |
|---|---|---:|---:|---:|
| can | (100, 100, 100, 100) | 11599 | 9999 | 200 / 0 |
| can | (100, 10, 100, 10) | 7738 | 4699 | 200 / 0 |
| can | (10, 100, 10, 100) | 4986 | 1955 | 200 / 0 |
| can | (10, 10, 100, 10) | 3574 | 1975 | 200 / 0 |
| can | (10, 10, 10, 10) | 1125 | 965 | 200 / 0 |
| square | (100, 100, 100, 100) | 15091 | 13491 | 200 / 0 |
| square | (100, 10, 100, 10) | 7078 | 4623 | 200 / 0 |
| square | (10, 100, 10, 100) | 9464 | 6424 | 200 / 0 |
| square | (10, 10, 100, 10) | 2335 | 1320 | 200 / 0 |
| square | (10, 10, 10, 10) | 1451 | 1291 | 200 / 0 |

Supported-demo counts and usable action-target frame counts per phase are included in `summary.json`. Nominal phase budgets can overstate effective supervision when a phase is shorter than the sequence horizon.

## Training and evaluation

| Job | State | Last logged epoch | Evaluated episodes | Success |
|---|---|---:|---:|---:|
| can_budget_100_100_100_100_seed0 | completed | 50/50 | 10 | in progress (3/10) |
| can_budget_100_100_100_100_seed0_ep200 | completed | 200/200 | 0 | pending |
| can_budget_100_10_100_10_seed0_ep200 | queued | 0/200 | 0 | pending |
| can_budget_10_100_10_100_seed0 | completed | 50/50 | 9 | in progress (1/9) |
| can_budget_10_100_10_100_seed0_ep200 | completed | 200/200 | 0 | pending |
| can_budget_10_10_100_10_seed0 | completed | 50/50 | 0 | pending |
| can_budget_10_10_100_10_seed0_ep200 | running | 81/200 | 0 | pending |
| can_budget_10_10_10_10_seed0 | completed | 50/50 | 0 | pending |
| can_budget_10_10_10_10_seed0_ep200 | running | 88/200 | 0 | pending |
| square_budget_100_100_100_100_seed0 | completed | 50/50 | 0 | pending |
| square_budget_100_100_100_100_seed0_ep200 | completed | 200/200 | 0 | pending |
| square_budget_100_10_100_10_seed0_ep200 | queued | 0/200 | 0 | pending |
| square_budget_10_100_10_100_seed0 | completed | 50/50 | 0 | pending |
| square_budget_10_100_10_100_seed0_ep200 | completed | 200/200 | 0 | pending |
| square_budget_10_10_100_10_seed0 | completed | 50/50 | 0 | pending |
| square_budget_10_10_100_10_seed0_ep200 | running | 82/200 | 0 | pending |
| square_budget_10_10_10_10_seed0 | completed | 50/50 | 0 | pending |
| square_budget_10_10_10_10_seed0_ep200 | running | 83/200 | 0 | pending |

## Interpretation

The 5,000-update pilot is a feasibility check. Establish an adequately learned full-data reference before interpreting small differences between allocations. The 20,000-update follow-up repeats the allocations from scratch with a matched schedule; it is not an extension of an already-decayed 50-epoch learning-rate schedule.

With only 20 evaluation rollouts and one training/subset seed, neither similar point estimates nor uniformly poor success establishes equivalence or validates the data-efficiency hypothesis. Square transport-heavy additionally has only 17 source demos with effective transport targets after window filtering.

No condition has completed all planned evaluation rollouts yet. Partial counts are progress only; no ranking is justified.


Success is reported only after the planned evaluation is complete. A logged epoch may still be checkpointing. Retained frames and admissible windows are different budgets; these conditions are not frame-matched.

## Inspect the cuts

- [Can timeline and phase clips](can/index.html)
- [Square timeline and phase clips](square/index.html)

Videos replay source demonstrations, not learned-policy rollouts. The small source-demo audit videos, plots and HTML are committed and viewable after cloning. Training rollout videos and model checkpoints remain outside Git.

Training was initially launched with inline evaluation, then resumed from upstream optimizer / EMA checkpoints with inline evaluation disabled. Resume is not bit-exact because upstream does not save all RNG states. No pre-resume success rate is used.

## Training I/O correction

Active checkpoints now use private NVMe scratch; resume snapshots are saved at epoch 1, every 10 epochs, and the final epoch. Named checkpoint schedules remain unchanged. Final models/configs are copied to persistent `artifacts/checkpoints/` before job completion. Original disk-backed runs are retained.

See `performance_profile.json` for TensorBoard-derived before/after epoch wall times and `gpu_profile.json` for the sampled GPU utilization. Storage migration resumed saved optimizer/scheduler/EMA state; continuation is not bit-exact because upstream omits full RNG state.

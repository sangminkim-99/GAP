# GAP: Learning Only What Matters for Robot Manipulation

**Do all phases of a manipulation task need the same number of demonstrations?**

GAP studies whether a policy can retain task success with many demonstrations near **grasping and placement**, and substantially fewer during **reaching and transport**. We first isolate the effect of demonstration allocation in robosuite / robomimic with a fixed Diffusion Policy. Real experiments are planned with a **UMI gripper and Franka Panda arm**. The project is not tied to plug insertion.

> Research hypothesis, not an established result: `(10, 100, 10, 100)` phase demonstrations may achieve success comparable to `(100, 100, 100, 100)` while using fewer demonstrated timesteps. Phase order is always **(reach, grasp, transport, place)**.

## Research questions

1. How much demonstration diversity does each phase actually require?
2. Does concentrating the budget around interaction outperform uniform allocation at the **same retained frame budget**?
3. Does the conclusion hold across tasks, data subsets, training seeds, and visual observations?
4. When phases are collected independently on a real robot, does this reduce **total human collection time**, including setup, resetting, annotation, and retries?

A tuple counts distinct source demonstrations contributing each phase. It does not count training epochs, sampled windows, or independent full demonstrations. `(10,100,10,100)` still draws from 100 source episodes: a retrospective ablation cannot by itself establish reduced human collection time.

## Scope and method

The first experiment changes **only admissible training windows**. It uses one ordinary observation-conditioned Diffusion Policy for the complete task, with no phase label supplied at inference. Network architecture, optimizer, action representation, rollout settings, and gradient update budget are matched between conditions. This separates data allocation from the effects of a phase router, planner, or new policy architecture.

The official [robomimic Diffusion Policy implementation](https://robomimic.github.io/docs/tutorials/training_diffusion_policy.html) supplies the policy, U-Net, diffusion scheduler, training loop, checkpoints, and simulator evaluation. GAP adds phase annotation, deterministic subset manifests, a thin sequence-index filter, and visual auditing. We do not copy or reimplement the diffusion network. The original [Diffusion Policy repository](https://github.com/real-stanford/diffusion_policy) is the architectural reference.

Initial controlled runs use low-dimensional observations to validate the allocation experiment. The main vision study will use camera observations plus robot proprioception, excluding simulator object state from policy inputs. Low-dimensional pilot results must not be presented as vision-only results. Strict RGB-only observations and wrist-only versus agentview+wrist observations are separate ablations.

Phase-aware policies, point representations, CAD-based 3D handoff, and replacing transport with a planner are possible follow-up experiments. They are not implemented or claimed as the first contribution.

## Tasks and phase boundaries

Start with **PickPlaceCan** and **NutAssemblySquare**, using robomimic proficient-human (`ph`) demonstrations in robosuite 1.5.1 format. Add Lift as a grasping diagnostic, and harder placement / assembly tasks only after the basic allocation effect is reproducible. The multi-arm robosuite task named `Transport` is distinct from our within-task transport phase.

| Phase | Start | End | Intended behavior |
|---|---|---|---|
| Reach | Episode start | Six frames before closing near the object | Free-space approach |
| Grasp | Six frames before closing | Six frames after sustained object lift | Contact, close, establish a grasp, initial lift |
| Transport | End of grasp context | Eight frames before target-region entry | Carry object |
| Place | Eight frames before target-region entry | Episode end | Final alignment, lowering / assembly, release / retreat when demonstrated |

`gap/phases.py` defines an intentionally simple **offline labeling baseline**:

- Three consecutive frames confirm an event. Closing means positive Panda gripper action and end-effector/object distance below 12 cm.
- Lift means object Z increases by 3 cm relative to its pre-grasp height; looking for lift starts after the closing event to avoid initial settling artifacts.
- Placement starts when object XY is within 6 cm of the median final object XY, at least five timesteps after lift.
- To include interaction context, grasp starts six frames before closing and ends six frames after lift; place starts eight frames before target-region entry. At 20 Hz these are 0.30 s / 0.30 s / 0.40 s. These constants are fixed before training across conditions. Ablate them rather than tuning against rollout success.
- A phase shorter than three frames or missing event rejects the demonstration. Rejections are recorded, not silently replaced with equal-duration cuts.
- The v1.5 Can / Square object vector stores world XYZ at `object[7:10]`, **not** `object[:3]`. Other dataset versions require verifying and changing `--object-pos-start`.

The final target is a labeling proxy derived from successful source trajectories, not a goal observation supplied to the policy. It can mislabel approach, recovery, and precision placement. Audit example clips before a full sweep; use task-specific contact / lift / goal geometry and boundary-threshold ablations for publication. Exclusion statistics must accompany results to reveal selection bias.

## Allocation experiments

| Condition | Reach | Grasp | Transport | Place | Purpose |
|---|---:|---:|---:|---:|---|
| Full-100 | 100 | 100 | 100 | 100 | Full-data reference |
| Interaction-heavy | 10 | 100 | 10 | 100 | Main hypothesis |
| Motion-heavy | 100 | 10 | 100 | 10 | Reverse allocation control |
| Transport-heavy | 10 | 10 | 100 | 10 | Transport-only high-diversity control |
| Uniform-10 | 10 | 10 | 10 | 10 | Low-budget reference |
| Budget sweep | 5–100 | 5–100 | 5–100 | 5–100 | Per-phase sensitivity curves |

These initial conditions are **not frame-matched**: phase durations differ. Add uniform episode and uniform window subsampling matched to the interaction-heavy condition's unique retained timesteps, then report both frame budget and source-episode diversity. Also compare total unique action targets after horizon filtering. These controls are required before attributing any advantage to interaction-aware allocation.

For each subset seed, sample a 100-episode pool from eligible successful episodes. Each phase uses a prefix of the same shuffled pool, so the 10-demo subset is nested inside the 100-demo subset, and Uniform-10 shares those same 10 complete episodes. Repeat subset seeds separately from optimization seeds. Remaining episodes are held out; no held-out source frames are admitted to training.

### Sequence integrity

The source HDF5 is unchanged. A manifest stores phase intervals `[start, end)`, retained demo IDs, and admissible source timestep indices. The upstream sequence loader reads original contiguous source frames:

- A window is admitted only when **all** frames used by frame stacking and the action prediction horizon are retained.
- Adjacent retained phases preserve real transition windows; excluded intervals are never stitched together.
- Frame-stack and sequence padding are disabled for **every condition**, including Full-100. No repeated terminal actions are introduced at cut boundaries.
- Observation normalization is disabled and action normalization is the identity, preventing excluded frames from changing normalization statistics.
- The current wrapper supports one source dataset per training run and verifies matching horizons and admitted-window counts.

The filtering removes windows around excluded boundaries, so frame counts alone overstate usable supervision. Every manifest records selected frames per phase and total admissible windows. The upstream loader may cache excluded source frames in host memory, but they are not sampled as model inputs or action targets. `supported_demos` and `usable_action_frames` quantify actual phase exposure after horizon filtering. In the first Square transport-heavy allocation, only **17 of the nominal 100 transport demos** contribute action targets because most transport segments are short. That condition is a horizon-filtering diagnostic, not a clean 100-demo transport comparison. A subsequent shorter-horizon or explicitly accounted boundary-context ablation is needed.

## Evaluation protocol

Use the same fresh simulator rollout seeds across conditions. Report full-task success, per-seed results, uncertainty across independent training/subset seeds, and success against retained frames, usable windows, source-demo diversity, and human collection time where measured. Use at least three optimization seeds and three subset seeds for the full study; the initial single-seed pilot is only a feasibility check.

Primary endpoint: **full-task success from the normal initial state**, not success starting at a phase boundary. Phase-start evaluations may diagnose failures but must be labeled separately. Also report grasp/lift success, conditional place success after lift, drops, action discontinuities near transitions, and failure videos when those metrics are implemented.

Pre-register a practical non-inferiority margin (e.g. 5 percentage points), sufficient rollout sample size, and uncertainty procedure. Similar point estimates or a short training run are not evidence of equivalence. Match update budgets first; report training wall time and exposure per retained window because smaller subsets are repeated more often. Separately examine convergence-matched and full-budget training.

## Setup and reproduction

Python 3.9+, a compatible PyTorch/CUDA installation, and a working headless MuJoCo renderer are required. Pin the simulator version to the dataset metadata. The initial server environment uses PyTorch 2.0.0+CUDA 11.8, numba 0.60.0, and robosuite 1.5.1; see `results/` for actual run status.

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
mkdir -p vendor
git clone https://github.com/ARISE-Initiative/robomimic.git vendor/robomimic
git -C vendor/robomimic checkout d309eaecc18acf4152a830a895a6984b8ac71b05
pip install -e vendor/robomimic 'robosuite==1.5.1' 'mujoco==3.2.3' 'numpy<2'
pip install -e '.[test]' 'numba==0.60.0'
python -m robomimic.scripts.download_datasets \
  --download_dir data --tasks can square --dataset_types ph --hdf5_types low_dim

python -m scripts.prepare --dataset data/can/ph/low_dim_v15.hdf5 --out data/can/manifests
python -m scripts.preview \
  --manifest data/can/manifests/budget_10_100_10_100.json \
  --out results/can --video
python -m scripts.make_configs --manifests data/can/manifests \
  --out configs/can --epochs 200 --steps 100 --seeds 0 1 2
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl OMP_NUM_THREADS=2 python -m scripts.train \
  --config configs/can/can_budget_10_100_10_100_seed0.json \
  --manifest data/can/manifests/budget_10_100_10_100.json
pytest -q
```

Training configs disable inline rollouts. Evaluate saved checkpoints separately, e.g. `CUDA_VISIBLE_DEVICES=4 MUJOCO_GL=egl python -m scripts.evaluate --checkpoint /path/to/model_epoch_50.pth --out results/evaluation/run.json --rollouts 20`. `scripts.eval_queue` services the eight pilot jobs on GPU 4. `scripts.train_queue` runs sequential jobs on each training GPU; `--resume-first` restores the upstream latest model and optimizer.

Repeat preparation/config generation for Square. Manifest paths are absolute to avoid accidental dataset confusion; regenerate them after moving datasets. `--pool` and `--budgets` control the selection (every budget must be ≤ pool).

Open `results/can/index.html` to inspect the actual cuts: phase-colored XY trajectory, height / gripper timeline, retained versus excluded intervals, exact source-frame boundaries, admitted training-window starts, the full source replay, and four separately playable phase clips. Selection examples include a fully retained demo and interaction-only demos. These videos replay recorded simulator states; they are **demonstrations, not learned-policy rollouts**.

For image experiments, generate camera observations from the **same** source states with the official `robomimic.scripts.dataset_states_to_obs` utility (`agentview`, `robot0_eye_in_hand`, 84×84), regenerate manifests against the resulting HDF5, and pass `--rgb` to config generation. Image-policy training and strict RGB-only inference require separate validation; the initial pilot does not run them.

## Real-robot study: UMI + Franka Panda

Use general pick-and-place tasks followed by precision placement / assembly. Collect reach, grasp, transport, and place snippets independently with explicit phase-start distributions, then compare with full-trajectory demonstrations. Count demonstration recording, scene resets, object preparation, failed attempts, annotation, calibration, and phase-start preparation in **total operator time**. Replay counting and recording duration alone are insufficient.

Keep cameras, control rate, action parameterization, observation history, and evaluation initial-state distributions matched. Verify camera / robot calibration and snippet-start coverage before interpreting results. If a planner replaces transport, compare it as a separate system-level method with explicit geometric priors, perception failures, and planning time. No real hardware motion is included in this repository's initial experiment.

## Repository

```text
gap/phases.py          Event labels and admissible-window computation
gap/training.py        Thin source-window filter around official robomimic training
gap/checkpointing.py   Resume-snapshot cadence; named checkpoints unchanged
scripts/prepare.py     Reproducible subset manifests, hashes, rejection audit
scripts/make_configs.py Matched official Diffusion Policy configuration generation
scripts/train.py       Training entry point with checkpoint resume
scripts/train_queue.py Sequential jobs per training GPU
scripts/evaluate.py    Paired-seed evaluation on an independent GPU
scripts/eval_queue.py  Evaluation queue for completed training jobs
scripts/summarize.py   Status, allocation counts, and measured success summaries
scripts/preview.py     Timeline plots, simulator playback, phase clips, HTML viewer
tests/                 Annotation / leakage / sequence-index regression checks
results/               Run status and viewable audit artifacts
```

Data, checkpoints, downloaded third-party repositories, and training rollout videos are excluded from Git. The small Can / Square source-demo audit clips, figures, HTML viewers, and result summaries are included so the cuts remain viewable after cloning. Preserve upstream licenses in the downloaded repositories.

## Status

This is an experimental research scaffold. The hypothesis is unproven. See [the experiment status](results/STATUS.md) for measured dataset statistics, executed checks, and completed versus pending training. No placeholder success rates should be interpreted as results.

## References

- [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://diffusion-policy.cs.columbia.edu/) and [official code](https://github.com/real-stanford/diffusion_policy).
- [robomimic](https://robomimic.github.io/) and its [Diffusion Policy training guide](https://robomimic.github.io/docs/tutorials/training_diffusion_policy.html).
- [robosuite](https://robosuite.ai/).
- [Universal Manipulation Interface (UMI)](https://umi-gripper.github.io/).

To refresh local artifacts from the running dirac experiment, run `bash scripts/sync_results.sh`. This pulls only result artifacts and generated configs. Re-run `python -m scripts.summarize` on the server for an updated progress snapshot.

## Training I/O

The pinned upstream trainer writes a roughly 1 GB `last.pth` and copies `last_bak.pth` after every epoch, independently of its named-checkpoint schedule. With four jobs and only 100 updates per epoch, this saturated the shared `/data2` disk and left GPUs waiting for writes. GAP now writes resume snapshots at epoch 1, every 10 epochs, and the final epoch (`--checkpoint-every`); named checkpoints keep their configured schedule. This changes persistence only, not policy parameters, loss, batch size, horizons, or update budget. At most nine completed epochs can be lost after an unexpected interruption.

The active dirac `runs/` directory points to private NVMe scratch under `/tmp/gap-<uid>/runs`. Original disk-backed runs are preserved in `runs_before_nvme_<timestamp>/`. On successful training, each worker copies the final named model and config to persistent `artifacts/checkpoints/<experiment>/` before marking the job complete. Evaluation prefers the runtime model and falls back to that archive. Intermediate scratch checkpoints are temporary; final artifacts and audit reports are preserved separately.

`python -m scripts.profile_progress` measures before/after epoch wall time from TensorBoard timestamps; `results/performance_fix.json` records the migration checkpoints. The migration resumes optimizer / scheduler / EMA state, but upstream does not restore all RNG states, so continuation is not bit-exact.

## Automatic experiment queue and interpretation

After the eight 5,000-update pilots, the next bounded plan contains ten **20,000-update** runs: Can / Square × Full-100, interaction-heavy, Uniform-10, transport-heavy, and motion-heavy. The first jobs prioritize full-data and interaction-heavy references. These runs start fresh with a matched 200-epoch schedule; extending a finished 50-epoch cosine schedule would not be the same experiment. They remain single-seed, low-dimensional experiments.

`scripts.sweep_worker` uses a shared file lock to claim each queued job exactly once. Four workers on GPUs 0–3 immediately claim the next pending condition when a job exits; a busy GPU is left alone. `results/convergence_plan.json` records the finite plan. Evaluation now uses two workers on GPUs 4 and 5 sharing per-condition file locks. Both consume one combined plan covering pilot and convergence checkpoints; completed evaluations are skipped. Training and evaluation proceed independently.

Completed evaluation counts and partial counts are reported separately in `results/STATUS.md`. Do not rank allocations using incomplete evaluations. If full-data success remains poor, first investigate convergence, policy settings and task failures rather than interpreting similarly poor allocation scores as data efficiency. Future evaluator processes also record maximum object lift and two sample rollout videos per checkpoint; these are diagnostics, not a validated grasp/contact classifier.

## Evaluation protocol: DDIM 10 steps

All current checkpoint evaluations use **DDIM with 10 inference steps and eta=0**, while preserving the checkpoint's trained forward-noise schedule. This is an inference-only change; network weights, trained diffusion steps, evaluation seeds, 20 rollouts and horizon 400 are unchanged. `gap/sampling.py` copies and checks the training scheduler settings, then switches the official policy's inference scheduler. Every result JSON records sampler type, step count and timestep list.

Previous DDPM-100 results, including completed and partial evaluations, are retained in `results/evaluation_ddpm100/`. They must not be mixed with the DDIM-10 comparison in `results/evaluation/`. All 18 pilot/convergence checkpoints are reevaluated under the unified protocol from `results/evaluation_plan.json`.

EGL's device ordering differs from CUDA ordering on dirac. `gap/rendering.py` queries `EGL_CUDA_DEVICE_NV` to map the physical GPU before launching a worker, so inference and sample-video rendering remain on the same GPU. This avoids accidentally occupying GPU 7 for graphics when inference uses GPU 4.

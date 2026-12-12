# GAP: Learning Only What Matters for Robot Manipulation

**Do all phases of a manipulation task need the same number of demonstrations?**

Current run: [official Square, 500 epochs](#active-experiment-official-square-500-epochs), all 16 combinations of phase budgets 200/20 for Square, followed by all 16 for Can. Training GPUs 0–3; rollout evaluation GPU4 only. The earlier robomimic sweep was stopped and its checkpoints deleted.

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

The initial pilot used the official [robomimic Diffusion Policy implementation](https://robomimic.github.io/docs/tutorials/training_diffusion_policy.html) for its policy, U-Net, diffusion scheduler, training loop, checkpoints, and simulator evaluation. The active 500-epoch study uses the original Diffusion Policy repository directly. GAP adds phase annotation, deterministic subset manifests, a thin sequence-index filter, and visual auditing. We do not copy or reimplement the diffusion network. The original [Diffusion Policy repository](https://github.com/real-stanford/diffusion_policy) is the architectural reference.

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
| Reach-heavy | 100 | 10 | 10 | 10 | Isolate additional reaching diversity against Uniform-10 |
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

## Active experiment: official Square, 500 epochs

The study began with the five conditions below, in `(reach, grasp, transport, place)` order. It now queues the complete **16-condition factorial per task: Square first, then Can**. Each of the four phases independently takes a budget of 200 or 20. The five original jobs are reused, so the extension adds 11 Square jobs and 16 Can jobs (32 total, 27 new).

| Condition | Source-demo budget | Input treatment |
|---|---|---|
| Full200 | `(200,200,200,200)` | All 200 complete original episodes; official dataset class, no phase filter |
| Reach20 | `(20,200,200,200)` | Restrict reach only |
| Grasp20 | `(200,20,200,200)` | Restrict grasp only |
| Transport20 | `(200,200,20,200)` | Restrict transport only |
| Place20 | `(200,200,200,20)` | Restrict place only |

Model, absolute-action conversion, loss, optimizer and EMA come from the unmodified official Diffusion Policy workspace and released Square-PH CNN config. We use all 200 episodes for training (`val_ratio=0`, unlike the released 2% validation split), batch 256 and seed 42. The intact full-data loader has 28,754 windows, or 113 batches per epoch, giving **56,500 optimizer updates in 500 epochs**. Its loader and shuffle are unchanged. Reduced datasets sample 28,754 windows with replacement each epoch, giving the same 113 batches and final partial-batch size. Epochs and the cosine schedule therefore cover equal updates across conditions.

Only reduced conditions use `gap.official_dataset.PhaseReplayDataset`. Boundaries are computed from the original v1.2 observations (`object[:3]` world position), rather than the v1.5 observation ordering. Every raw frame in an official 16-step window must belong to an admitted phase. Original episode-end padding is preserved, and phase boundaries are never padded or stitched. Normalization uses official formulas fitted solely on frames belonging to admitted windows; excluded raw frames do not influence its statistics. `scripts.validate_official500` checks intact baseline loading, exclusion boundaries, normalization isolation, and tensor shapes against the real dataset. The admitted windows are 28,754 / 19,191 / 20,805 / 24,265 / 16,706 in the table's order, and effective phase-demo counts match all requested budgets.

Training uses GPUs **0–3**. Expanded-plan workers wait for their existing worker to exit, then consume the extended queue without interrupting training. Can jobs depend on all 16 Square training jobs reaching a terminal state; a failed Square run remains reported as failed and does not prevent the entire Can study. Within each task, idle GPUs immediately claim the next pending condition. **Rollout evaluation uses GPU4 only.** The upstream training loop is called directly; the wrapper changes data sampling and defers inline rollouts. It explicitly saves the final epoch because upstream periodic saves end at epoch 450 for a 500-epoch run. After training, the final model is archived and independently evaluated using the original runner, DDPM100, 50 test seeds starting at 100000, and horizon 400. No rollout-based checkpoint selection is used for this pilot. `results/official500_plan.json` and `results/official500_jobs/` record the bounded queue and its status. `scripts.extend_official_factorial` generates all 32 matched configs; `scripts.continue_official_factorial` records predecessor and successor worker PIDs in `results/official500_followup_workers.json`. Workers reload the plan between jobs. Can uses its own released CNN config and original PH absolute-action dataset; its intact baseline has 21,807 windows and 86 batches per epoch, so all Can conditions use 43,000 updates. Square remains at 56,500. Full200 for each task uses the intact official dataset loader. All 32 conditions pass boundary and normalization-isolation checks; effective per-phase coverage is reported rather than assuming nominal budgets survive window filtering. Lift, ToolHang and Transport require different phase definitions and are outside this finite queue.

The released pretrained `train_0` best model separately achieved **96% (48/50)** in our official-runner evaluation. Its published selection score is 1.000; these are distinct evaluations. This validates the new environment, and is separate from the fresh 500-epoch Full200 comparison.

## Active baseline: official pretrained Square policy

The user stopped the GAP pilot sweep and requested the official pretrained baseline. All project-owned legacy training/evaluation workers were stopped; 114 legacy checkpoints (111.48 GiB) were deleted on dirac. Source datasets, code, result JSON and videos remain. `results/legacy_cleanup.json` records the cleanup. The queued 200-demo retraining job was cancelled before training. Earlier queue descriptions below are historical, not running work.

The active baseline uses the unmodified [official Diffusion Policy code](https://github.com/real-stanford/diffusion_policy) and the published Square-PH CNN `train_0` best checkpoint, `epoch=1750-test_mean_score=1.000.ckpt`. The filename's 1.000 is a published selection score, not our measured result. Original evaluation uses the checkpoint's absolute actions, stored normalizer and DDPM-100 scheduler, 50 test initializations starting at seed 100000, and horizon 400. This replaces the GAP wrapper's delta-action/DDIM10 evaluation for the official baseline. Training is unnecessary for this checkpoint baseline. From the GAP root on dirac, run `.venv-official/bin/python -m scripts.evaluate_official --gpu 4` after installing the official dependencies and placing the original `low_dim_abs.hdf5` under `vendor/diffusion_policy/data/robomimic/datasets/square/ph/`. The wrapper calls upstream `eval.py` without policy or runner overrides; results and sample videos go to `results/official/square_ph_cnn_train0/`.

The released training config specifies the 200-episode PH source dataset, batch 256, and 5,000 epochs; the public training log ends at zero-based global step 549999 (550,000 updates). Best-checkpoint selection at epoch 1750 differs from the final model at epoch 4999. Files and source URLs are recorded in `results/reference/square_ph_cnn/`. The public metrics use their own checkpoint aggregation criteria; do not equate the best and final models.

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

## Reach-only allocation

Reach-heavy `(100,10,10,10)` was added for both Can and Square at 20,000 updates, seed 0. The original source pool, phase boundaries, and exact 10 demo IDs for grasp/transport/place match Uniform-10; only reach expands to 100 demos. Its retained windows are 3,689 (Can) and 4,594 (Square), and 100 reach demos contribute usable targets in both tasks. These are not frame-matched comparisons. `scripts.add_reach` validates the selections and identical non-name policy configs, appends the jobs under the shared queue lock, and schedules their DDIM10 evaluations after the current evaluation workers finish. `results/reach_plan.json` records the two jobs.

For context, the original Diffusion Policy paper uses a 200-demo Square-PH dataset (Square-MH has 300). Its CNN policy reports Square-PH state success 100% / 93% and visual success 98% / 92% for best-checkpoint / checkpoint selection as defined by the paper, averaged over three training seeds and 50 initial conditions each. [Paper, Tables 1–3](https://arxiv.org/html/2303.04137v5). Our current 100-demo, short-update, single-seed, low-dimensional runs with 20 evaluations and DDIM10 are allocation experiments, not a reproduction of those published scores. A low full-data reference must be resolved before claiming phase-data efficiency.

## Official training time estimate

A short RTX 3090 benchmark of the official checkpoint model and optimizer at batch 256 measured 0.0413 seconds per update over 20 timed updates after 3 warm-up updates. This uses synthetic GPU-resident data and excludes loading, EMA, saving and rollout evaluation. Pure optimizer work for 550,000 updates projects to 6.31 hours; an initial planning estimate for training with overhead is 8–12 hours, with intermediate rollout evaluation additional. This is an estimate, not a completed training measurement. See `results/official_training_speed.json`.

## Full-factorial coverage caveat

The 200/20 labels count selected source demonstrations, while actual usable supervision can be lower after the official 16-step window filter. Square `(200,20,200,20)` and `(20,20,200,20)` retain effective transport targets from only **39** demos despite selecting 200; the corresponding Can conditions retain 198. These conditions must not be described as having 200 effective transport demos. `results/STATUS.md`, `summary.json`, and `official500_validation.json` report effective counts alongside nominal budgets. This limitation is preserved and reported rather than changing horizon, loss, padding or model settings within the comparison.

## Local live monitor

Open **http://127.0.0.1:8765** on the local machine. The monitor shows per-condition loss curves, update progress, nominal/effective phase budgets and final evaluation success. Choose Square or Can and select up to eight conditions to overlay. The page refreshes from a local cache; a background collector pulls scalar snapshots from dirac every 60 seconds. Snapshot age and SSH errors are visible, so stale values are not presented as current progress. This monitor does not use W&B.

The monitor is bound to loopback only and serves only `web/monitor/` and its scalar snapshot. It transfers neither datasets nor checkpoints. Completed epochs show average loss; an in-progress epoch shows the most recent batch loss. Released pretrained performance is labeled separately from the fresh 500-epoch full-data baseline.

To start it again when it is not already running:

```bash
rsync -az scripts/export_dashboard.py dirac.3dv.kr:robotics/GAP/scripts/
python3 -m scripts.local_monitor --port 8765 --interval 60
```

`results/dashboard/server.json` records the running local server PID and URL. Runtime cache and server state are excluded from Git. The existing SSH host configuration supplies the dirac username/port; no new credentials are stored.
# Point-encoder extension — implementation in progress

The next Square pilot adds an ordered sparse 3D-point encoder before the existing official Diffusion Policy U-Net. The official diffusion objective, absolute-action outputs, optimizer and EMA remain in place. [ATK](https://arxiv.org/html/2506.13867v1) motivates task-relevant keypoint inputs; this extension does **not** reproduce ATK's learned selection mask or visual tracking pipeline.

Current implementation: `gap/point_policy.py`, `gap/point_geometry.py`, `gap/point_dataset.py`, `gap/point_runner.py`, and `scripts/prepare_point_bridges.py`. At this checkpoint these modules have passed Python syntax compilation only; runtime tests, experiment configuration, and training launch are still pending. There are no new point-policy success results yet.

The first stage uses simulator-pose-derived virtual 3D anchors, not detected visual points. It compares full 200-demo training with reduced reach/transport supervision and endpoint-generated transport. Synthetic observation/action pairs preserve the grasp's rigid attachment, use only admitted grasp/place boundaries, and exclude the discarded transport interior. Bridges with incompatible attachment at the destination are rejected. The initial generator pairs contact endpoints from the **same** source demonstration; independently collected or cross-demonstration composition is a later experiment. Generated paths are geometric proposals, not yet certified as collision-free or verified by simulator replay. A source-code HTML preview is generated alongside each synthetic dataset.

---

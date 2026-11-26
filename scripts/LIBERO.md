# Local LIBERO OGPO experiments

Run `uv sync --extra cuda12` to create the separate `.venv`. The simulator runs
in the existing `robometer-policy-learning/.venv-policy`; this avoids mixing
LIBERO's robosuite/MuJoCo dependencies with OGPO's JAX environment.

The reusable launcher is `scripts/libero.py`, with `smoke`, `benchmark`, `run`,
and sequential `queue` modes. Each task is specified by a JSON file. Current
specs live in `/data/rohan/Reward-Modeling/ogpo_libero/`.

```bash
.venv/bin/python scripts/libero.py run --gpu 0 --spec /data/rohan/Reward-Modeling/ogpo_libero/libero_90_task29.json
```

## Initial experiment

- One seed (100), sparse simulator reward, per task: LIBERO-90 task 29 and LIBERO-10 task 8.
- Frozen `pi05_libero` PaliGemma features from both cameras, plus 8D robot proprioception.
  This trains a separate flow actor; it does not restore the pi0.5 action expert.
- All 50 demonstrations per task for BC. Task 29: 6,107 transitions; task 8: 20,794.
  No held-out BC loss is claimed. Evaluation uses official initial states 25–49,
  disjoint from online training states 0–24; overlap with demonstration initial
  states is not established. LIBERO-90 task 29 becomes in-task BC training data
  for this new actor, even though it was held out of pi05_libero's documented training suites.
- Up to 500k BC updates, batch 256, matching the original image script's early
  stop at >=45% ODE success (with 25 episodes, first passing rate is 48%).
- 200k physical online steps, one environment, four-action chunks, 20k physical
  steps before online updates. 25 episodes per evaluation at 10k online steps;
  BC evaluations every 20k updates. The upstream runner skips online evaluations during warm-up; the first online evaluation is at 20k physical steps. Upstream also evaluates its SDE policy;
  ODE and SDE results are logged separately and must not be pooled.
- Sparse training reward is simulator reward minus one (-1 before success,
  0 at success), matching OGPO's Robomimic convention. Success terminates an
  episode; a 600-step horizon truncates it. Reward convention differs from our
  earlier 0/1 DSRL baseline and must be labeled in comparisons.
- Feature extraction is cached/resumable. Demo terminal next observations are
  repeated only at terminal transitions with bootstrap mask zero.
- Local CSV only (`OGPO_LOCAL_ONLY=1`), no W&B session. BC/actor saves overwrite
  `params_latest.pkl`; online agent/replay backups keep only the latest stage.
- Task 29 uses GPU 0. Task 8 was moved to GPU 1 after the pre-existing GPU-1 run finished; no existing training process was stopped.

## Runtime estimate

### 50k sparse versus Robometer comparison (2026-10-28)

Specs ending in `_sparse_50k.json` and `_robometer_50k.json` run fresh RL
from identical immutable BC checkpoints for each task: task 29 uses BC-1,000
(selection ODE 36%, SDE 88%); task 8 uses BC-220,000 (ODE 16%, SDE 24%).
Each runs 50,000 physical training steps, including the original 20k warm-up,
with one environment and four-action chunks. Fresh baseline and online
evaluations use 25 episodes per sampler. Evaluation is at 20k, 30k, 40k, 50k.

`reward: robometer` uses the existing isolated `.venv-reward` RPC worker,
the original `robometer/Robometer-4B`, and the verified always-softmax decoder.
Every physical training step is scored using up to eight evenly spaced
agent-view frames from the observed episode prefix. Reward is progress minus
one, so both arms retain [-1, 0] rewards and the same critic bounds. Success
buffer membership uses Robometer success probability >=0.65, not simulator
labels. Evaluation always uses simulator success. Simulator success termination
is shared by both arms; this is not a fully simulator-independent setup.
No demonstration rewards are mixed into online RL (offline_ratio=0).

The sparse runs start first on GPUs 0 and 1. A named queue with `--after-spec`
for both sparse specs waits for successful completion, then runs the two
Robometer specs sequentially, with policy GPU 0 and reward GPU 1. It checks
that both GPUs are idle before each learned-reward run, and blocks if a sparse
dependency fails. Status is in `queue_gpu0_robometer.json`.

### Initial benchmark

A 1,000-update synthetic cached-feature benchmark on RTX 4090 measured 107 updates/s
with the actual actor architecture, batch size, and sampler: about **1.3 hours
for 500k BC optimizer updates**. This excludes feature extraction, compilation,
rollout evaluations, and online RL. It is an estimate, not an end-to-end BC timing.
The upstream BC success threshold can stop BC well before 500k updates. Task 29 actually stopped at 20k updates with 76% ODE success (19/25). The real BC loop measured about 112 updates/s; feature extraction took 6.7 minutes and the first ODE/SDE evaluations added about 8.5 minutes. CSV step counters include preceding BC updates; subtract the actual BC count for physical online-step plots.

Outputs, console logs, task specs, benchmark JSON, and queue status are under
`/data/rohan/Reward-Modeling/ogpo_libero/`. The two jobs now run in parallel on GPUs 0 and 1; see `queue_gpu1.json` for task 8.

## Native pi0.5 action-expert LoRA (2026-10-29)

`scripts/pi05_ogpo.py --spec <json> --gpu 0` is the separate native-head
OGPO implementation. `ogpo/pi05_lora.py` provides the pretrained transformer
actor and denoising-chain likelihood gradients. It does **not** initialize the
small BC actor, train on task demonstrations, or update the vision backbone.
The existing simulator/reward bridge is reused unchanged.

Environment: `.venv-pi05`, created using `uv venv`, with the pinned packages
from `/data/rohan/Reward-Modeling/.venv-pi0`, plus h5py 3.15.1 and Gymnasium
1.2.3. It uses OpenPI's JAX 0.6.2 / Flax 0.10.2 runtime; do not synchronize
it against the MLP OGPO project's newer JAX requirements.

- Checkpoint: `/data/rohan/Reward-Modeling/pi0_checkpoints/pi05_libero`.
- Rank-32 attention/MLP LoRA in the native Gemma action expert: 22,118,400
  trainable parameters. A matrices start random, B matrices zero. All base
  weights, including action projections, stay frozen.
- Native 10-action, 32-dimensional flow output; execute first four 7D actions.
  Preserve native image transforms, state tokenization, normalization, and
  unnormalization. Ten integration steps. Adapt native reverse time to OGPO's
  forward-time convention; no clipping of intermediate native action latents.
- OGPO clipped chain-likelihood objective (epsilon .01), conservative ensemble
  group advantages, constant .005 noise and upstream marginal-score correction,
  EMA adapters (.005), and online success-buffer flow-matching regularization
  (.1). Never backpropagate through Q or sampled chains. Accumulate exact
  likelihood gradients across nine stochastic integration steps; final step
  is deterministic, matching upstream OGPO. Likelihoods are normalized by
  action dimension and ten denoising steps.
- Native-head compute adaptation: one sampled replay state ×32 action proposals
  per actor update, 16 chunk transitions per critic batch, one actor/critic
  update per collected chunk after 20k physical warm-up steps. This is **not**
  the MLP runs' per-physical-step update frequency or batch256 setting.
- Critic: ten 5×512 MLPs over frozen prefix features + proprioception and the
  executed four-action chunk; gamma .99, discounted chunk reward, gamma^length
  bootstrap, mean over eight fresh target-policy candidates for TD targets.
  Conservative policy advantages use consensus across critic heads.
- Reward arms: simulator success minus one, or original Robometer-4B progress
  minus one. Robometer success probabilities supply success-buffer labels;
  simulator success still terminates episodes. No offline replay is loaded.
- Evaluation: 25 episodes each of single-sample ODE and SDE using the same EMA
  adapters; **no untrained-critic best-of-N selection**. Step-zero evaluation
  is the original action head with zero adapters. Then evaluate each10k physical
  steps, including during warm-up. Warm-up collects with the pretrained ODE.
- One env, seed100, 50k physical steps. Sparse first on GPU0; learned reward
  follows with policy GPU0/reward GPU1. Queue checks both GPUs are free.
- Rolling `latest.pkl` contains only adapters, optimizer states, and critic;
  never serialize the frozen base model. Raw replay stays in RAM; the saved
  checkpoint alone is **not** a full replay/RNG training-resumption snapshot.
- `--smoke` verifies zero-LoRA/native agreement, finite likelihood gradients,
  and a nonzero adapter update; smoke weights never initialize a proper run.

These are native-head OGPO experiments with explicit compute adaptations,
not a claim of reproducing the original paper's exact hyperparameters.

## Task 02: original OGPO MLP path (2026-10-29)

New specs `libero_90_task02_*_20261029.json` use task 02 (zero-based),
KITCHEN_SCENE10, “put the black bowl in the top drawer of the cabinet”.
The 50 demonstration trajectories contain 6,208 physical transitions.
Frozen `pi05_libero` features condition a newly initialized 4×512 flow MLP.
Agent settings are taken from upstream `scripts/ogpo/square_image_paligemma.sh`,
including actor/critic batch256, actor group32, UTD1, tapered noise .05,
BC regularizer coefficient1, and its optimizer schedules. This differs from
our older MLP runs' constant-noise preset, and from the custom native LoRA runner.
LIBERO termination, 600-step horizon, budgets and evaluations remain local adaptations.

BC runs the full5,000 updates and evaluates25 episodes per mode every500.
Selection uses ODE only: preserve the first checkpoint with measured success
in inclusive [.25,.50]; if the first evaluation exceeds .50, preserve it instead.
The selected checkpoint is immutable while the rolling BC checkpoint continues
through5,000 updates. If no checkpoint qualifies, RL is blocked rather than
silently selecting an unrequested policy. Selection is not an independent eval.
`scripts/libero.py` resolves `bc_selection_spec` after the BC queue completes,
records the checkpoint hash, and restores the same complete BC state for both arms.

Both reward arms use50k physical steps, one env, four-action chunks,20k warm-up,
25 ODE and25 best-of-8 SDE evaluation episodes at the original runner's intervals
(0,20k,30k,40k,50k). During BC, best-of-8 SDE ranks with untrained critics;
this is why checkpoint selection is based on ODE. Replay remains CPU-resident.
Logs and figures are local; latest checkpoints roll, plus one selected BC checkpoint.

Co-location test with the actual original float32 backbone failed while loading
Robometer: backbone process≈16.4GiB, leaving too little for Robometer-4B.
Preserve original precision/batches: BC and sparse RL useGPU0; then Robometer RL
usesGPU0 for policy/backbone andGPU1 for rewards. Do not infer fit from head size.
The reusable `memory-sanity` launcher mode exercises real encoder/simulator/reward
inference and three original full-batch actor/critic updates with synthetic replay,
including the success regularizer. It saves timing/peak-memory evidence, never weights.

### Task02 precision revision

The user requested bfloat16 after the float32 co-location failure. Task02's
BC and both RL specs now set `agent.encoder_dtype=bfloat16`. The frozen SigLIP
and Gemma weights are cast on CPU before GPU transfer; transformer computation
uses bfloat16. RMSNorm/softmax reductions and feature mean-pooling retain float32
where appropriate. The trainable MLPs, critics and Adam states remain float32;
original batch256/group32/UTD1 settings are unchanged.

The interrupted float32 BC attempt is archived under `superseded_fp32/`.
BC restarts from scratch with a regenerated cache, whose identity includes
encoder precision; float32 features/checkpoints must not initialize these runs.
The `memory-sanity` mode also optionally compares eight demo observations with
a reference feature cache (`precision_reference_cache`). Numerical agreement
is recorded separately from policy success; it is not a performance-equivalence
claim. The new bfloat16 co-location test is the RL launch prerequisite.

Bfloat16 co-location validation passed: peak18,355MiB of24,564MiB, with
batch256/group32, success regularization, and actual eight-frame Robometer
inference. Eight demo-frame pairs versus archived float32 features gave
minimum cosine0.9999405 and relativeL2 error0.0098746; proprioception unchanged.
Evidence: `task02_mlp_bf16_colocation_sanity/memory_sanity.json`.
After the shared BC producer completes, sparse runs onGPU0 and Robometer runs
onGPU1 with backbone/head/reward co-located. Both queue dependencies now wait
only for BC and require the passing bfloat16 sanity result.

### Additional task02 RL seeds (2026-10-30)

Seeds101 and102 per reward restore the existing selected BC-2000 checkpoint
(hash aa2f443f4e3891ff84b6406c17c722670adbdff67082578a667c284665c10d41).
No BC retraining; frozen bfloat16 backbone and all RL hyperparameters/budgets
are unchanged. New seeds explicitly reseed the restored agent RNG in addition
to environment/replay RNGs, without modifying restored network parameters.
GPU0 queues sparse101 then102; GPU1 queues co-located Robometer101 then102.
The dashboard comparison_id groups seeds100–102 and shows per-checkpoint means
and95% t intervals across available seeds (Wilson episode intervals for one seed).
All RL seeds share one BC checkpoint; this does not estimate BC-training variation.

### Fresh task02 100k runs (2026-10-30)

Ten fresh runs, seeds100–104 for sparse and Robometer, start from the same
selected BC-2000 checkpoint. They do not continue the earlier50k RL runs.
`comparison_id=task02_pi05_bf16_mlp_bc2000_100k` keeps them separate from50k
results, with seed means, intervals and faint per-seed curves in one comparison.
GPU0 queues five sparse runs; GPU1 queues five co-located Robometer runs.
BC is not retrained, and existing bfloat16 demonstration features are reused.

Total budget100k physical steps per run; one environment, original batch256,
group32, UTD1,20k warm-up. Evaluations remain25 episodes per ODE/SDE mode at
step0 and20k,30k,…100k. Original learning-rate schedules remain unchanged.

LIBERO launcher now defaults `save_replay_buffer` to false and exports
`OGPO_SAVE_REPLAY_BUFFER=0`. Explicit true enables legacy full-buffer snapshots.
The shared saver retains rolling agent/optimizer state and metadata, recording
`replay_buffer_saved=false`, and never serializes replay when disabled.
The non-LIBERO saver default remains backward compatible unless this environment
setting is supplied. Replay still lives in RAM during training. These weight-only
checkpoints are not full replay resumes; evaluation data and logs remain intact.

## LIBERO-GOAL task07 (2026-11-03)

One seed100 per reward, 100k physical RL steps, one environment, shared fresh BC5k on 50 demos with evaluations every500. Frozen BF16 pi05_libero encoder and original OGPO flow MLP. Specs use `bc_checkpoint_selection: "final"`: the reusable launcher requires final ODE/SDE evaluations and restores the completed BC checkpoint regardless of success, recording its hash and measured rates. BC precedes both reward queues; sparse GPU0 and colocated Robometer GPU1. Replay snapshots disabled.

Task07 restarted with 25 demos at user request after the 50-demo BC completed; both dependent 50-demo RL runs were stopped. New `libero_goal_task07_25demos_*` specs use the first 25 trajectories in numerical demo-ID order and a fresh feature cache. The reusable dataset loader now enforces `num_demonstrations` (previously all demos were loaded). BC remains5k/eval500; final checkpoint initializes one sparse and one Robometer seed for100k physical steps.

Task07 selection correction: `agent.bc_select_policy=positive_below_half` preserves the first evaluated checkpoint with0<ODE<.5. Until one qualifies, it maintains the lowest positive ODE checkpoint as fallback; zero never qualifies. Full BC5k/eval500 completes before RL resolves the saved selection. Only the selected and rolling weights are retained. This replaces final-step and fixed2500 selection for the current campaign.

## Success visitation matching on the OGPO MLP (2026-11-22)

The parent `scripts/run_success_visitation.py` first trains a fresh task02 BC
head on the first30 demonstrations in numerical demo-ID order, for5000 optimizer
updates. Every500 updates it evaluates25 episodes each for ODE and SDE. ODE
selects the first checkpoint in inclusive[25%,50%]; if none qualifies, it retains
the smallest strictly positive rate across all ten checkpoints. All-zero results
block RL. BC early stopping is disabled, so all5000 updates complete even if an
earlier checkpoint qualifies. Selection is not an independent confirmation.

The selected complete BC state initializes fresh SVM RL seed100 for100k physical
steps. Its path, hash and selection metrics are recorded. This new30-demo start
differs from the reused historical sparse curves'50-demo BC-2000 start. Those
curves provide context, not a matched-initialization ablation. No demonstration
samples are added to the discriminator or online RL replay.

Set `reward: "svm"` in a LIBERO spec to enable `ogpo/success_visitation.py`.
Its small three-hidden-layer256 MLP sees the4104D frozen observation plus the7D
physical action, and uses balanced binary cross entropy over whole successful
versus failed training episodes. Adam1e-4, batch64,32 updates per1000 physical
steps; lambda.05, clipping20. These parameters live in the spec's `svm` object.
A single stationary classifier pools transitions over time. No WGAN penalty,
learned image encoder, or expert-versus-policy discrimination is introduced.

Replay retains raw0/1 outcomes and rescoring occurs before sequence discounting
at every sample. The existing20k warm-up contributes initial classifier data and
counts inside the100k budget. Until both classes exist, process reward is zero.
Only completed training episodes are labeled; evaluation rollouts are excluded.
Q bounds expand to[-100,200] at gamma.99. The historical sparse baseline used
-1/0 outcomes, so the comparison changes the outcome offset too; with variable
termination this is a material caveat, not a harmless constant shift.

Fresh, pure-online OGPO with frozen pre-encoded features is supported. Mixed
offline RL, phased Q warm-up, stored MC targets, and replay resumes are rejected.
The rolling discriminator file includes its optimizer; absent replay and RNG
state, it is not an exact resume checkpoint. `svm.csv` logs balanced training
accuracy, class counts, logits, loss, and skipped one-class updates (not held-out
accuracy). The launch monitor refreshes the atlas comparison JSON during a run.

The parent atlas's `success-visitation.html` documents the objective, input, MPAIL
comparison, baseline plots, launch status, and explicit deviations from the paper.

### November 23 correction: completed SVM-labeled runs were inactive

The runner originally checked cfg on EpisodeMonitor rather than the unwrapped
LiberoEnv, silently skipping SVM initialization. Seeds100–104 have no classifier
logs/checkpoints and are unshaped0/1 sparse runs, not valid SVM experiments. Their
logs/specs are retained. The parent atlas `svm-audit.json` records the evidence.

The corrected runner reads the unwrapped configuration, saves an initial
discriminator state, prints its activation, and updates every1000 physical
steps before another RL batch. Sampled transitions are always scored
with current discriminator parameters before discounted sequence returns. New
specs retain `svm.update_every: 1000` and32 gradient updates per trigger,
following paper Appendix D, Table5.
Tests now use EpisodeMonitor and3-step episodes to verify the actual activation
path and periodic update count, independently of episode boundaries, including
warm-up and one-class skips.

### Evaluation videos, reward overlays, and rolling training success

`ogpo/svm_logging.py` provides `TrainingEpisodes` (completed-episode-only CSV,
rolling window20) and `EvaluationArtifacts` (read-only classifier reward scoring,
calibrated EEF paths, single-image overlays, NPZ data, and streamed MP4s).
`evaluate(..., observer=...)` observes the same25 scored episodes; four of them
are recorded per sampler for `eval_logging.record_seed` only. No extra episodes
are collected. ODE/SDE labels are explicit at the runner call sites. Evaluation
runs at10k physical-step boundaries even before the20k policy-update warm-up ends.
The discriminator still uses32 updates every1000 physical steps; evaluation
neither updates it nor inserts held-out states into replay.

Recording defaults to literal seed0. The historical campaign starts at100; use
`--record-seed 100` explicitly to record that first campaign seed instead. Overlay colors are the learned
process term, not the terminal simulator reward. Every seed saves all25 projected
trajectories on its first held-out episode's background, with that state ID and
classifier readiness/update count recorded in the manifest.

## MPAIL2-style WGAN reward (`reward: "wgan"`)

`ogpo/wgan_reward.py` ports the MPAIL2 stack's reward (sfaddabs on `tyler/libero`) to OGPO:
a WGAN-GP critic f(s, s') on the frozen 4104D features, standardised by the demo
statistics ([512, 512] SiLU + LayerNorm, no output bias, Adam 3e-4, GP coeff 100 at
target gradient 1, one update per physical step).

- Positives: demo transitions, plus the learner's success-episode transitions at
  `success_positive_frac` 0.5 once their replay share passes `success_positive_gate`
  (0.05), linear over `success_positive_ramp` (0.05).
- Negatives: replay transitions with success episodes excluded.
- Success-frame term (`success_frame: true`, coeff 1, its own GP): transitions into a
  success frame (each demo's final frame; the pool's success terminals) against replay
  minus success-frame rows.
- RL reward, relabeled at every replay sample:
  `outcome_weight * outcome + scale * clip(f - expert_level, ±clip)`, where expert_level
  is a 0.99 EMA of f on the demo positives. Defaults scale 0.0025, clip 400 and
  outcome_weight 0 (pure IRL) give Q bounds of ±100 at γ 0.99. The clip is in f units
  and must sit outside the demo-learner gap: on task 2 the gap was ~137 by 1.6k steps,
  so the first try (clip 20) put every policy transition at -1. `reward_saturated_frac`
  in wgan.csv reports the share of replay at the clip.

Settings live in the spec's `wgan` object. `wgan.csv` logs the margins, GP, expert level
and the shared learned-reward diagnostics every `log_every` (1000) updates. The
diagnostics are `drift_*_lag{k}` (reward in force vs k intervals ago, on a replay probe)
and `qlag_*` (critic TD loss on one batch relabeled under each version; ratio < 1 means
Q fits the older reward better). Versioned critic snapshots go to `wgan_snapshots/`.
SVM logs the same diagnostics to `svm.csv` and its snapshots to `svm_snapshots/`.

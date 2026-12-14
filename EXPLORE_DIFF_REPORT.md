# EXPLORE_DIFF_REPORT — the Sep-16 runs vs the kill test

Date: 2026-12-14. Branch: `jax-engine`.

Question: the Sep-16 wandb runs (3 seed pairs, explore ahead between 1.45M
and 1.8M total steps) are the evidence the kill test is checking. What is
different — config, code, or protocol — between what those runs executed
and what the kill test executes?

Every claim is labelled:
- **verified** — a command was run and its output is quoted/recorded here
- **read in code** — follows from reading the named file:line on both sides
- **assumed** — neither; stated as an assumption

Sandbox note: everything here was done in the cloud sandbox (CPU, no GPU,
stand-in 150k-row dataset for proof runs). Nothing in this report is a pod
result unless it says Daniel pasted it. Part 2's actual run configs and
Part 4's actual comparison numbers require the pod; the commands are at
the end.

Worktrees (verified — created in the sandbox):

    git worktree add /home/user/sep_8722bfc 8722bfca39b20acdb4aa3bc0935af241d412fdb4
    git worktree add /home/user/sep_f8d813e f8d813e38c16836b1a865a41f46ad626d2b3c00a

`jax-engine` checkout untouched. Line numbers prefixed `sep:` are in the
8722bfc worktree; unprefixed JAX-side ones are on `jax-engine` HEAD.

The runs being compared (from Daniel's message, 2026-12-14):

| pair | explore run | combined run | commit |
|---|---|---|---|
| seed 0 | t4_wm_explore_s0 | t4_combined_s0 | 8722bfc |
| seed 1 | t4_wm_explore_s1 | t4_combined_s1 | 8722bfc |
| seed 2 | t4_wm_explore_s2 | t4_combined_s2 | f8d813e |

Launch commands (verified — `sep:COMMANDS.txt:17-33`): each run is
`train_wm_explore.py` / `train_combined.py` with
`--general.env_name=cube-triple-play-singletask-task4-v0
--general.num_offline_steps=1000000 --seed=K`; everything else is the
commit's `configs.yaml` defaults: num_online_steps 1,000,000, eval_every
10,000, eval_episodes 20, start_training 5,000, log_every 100
(`sep:configs.yaml:25-32`). Caveat (assumed until Part 2's wandb pull
confirms): COMMANDS.txt records the intended commands; the wandb run
config is the ground truth and is what the pull script fetches.

---

## Part 1 — exact diff between the two Sep commits

`git diff 8722bfc f8d813e` (verified — run in the repo) touches 5 files,
182 insertions / 42 deletions. Commit message of f8d813e: "Match four
training details exactly to the reference qc repo". Every changed
key/value:

**configs.yaml** — one key:

| key | 8722bfc (seeds 0,1) | f8d813e (seed 2) |
|---|---|---|
| chunk.replay_capacity | 1000000 | 2000000 |

**sac_chunked/experiment.py** — the runtime capacity rule:

| | 8722bfc | f8d813e |
|---|---|---|
| capacity | `max(replay_capacity, dataset_size + num_online_steps + 1)` (sep:experiment.py:211) | `max(replay_capacity, dataset_size + 1)` |
| effect on cube-triple (3M-row dataset) | capacity 4,000,001 — **offline data never evicted, online region real** | capacity 3,000,001 — **online steps wrap the ring and overwrite the oldest offline rows** (the reference rule) |

Also in experiment.py: `agent_update` switched from two sequential calls
(`update_critic` then `update_actor`) to the single joint
`arm.policy.update(...)` call.

**sac_chunked/replay.py**:
- ring size accounting `self.full` → reference `size = max(pointer, size)`
- dataset actions clipped to ±(1 − 1e-5) on load (8722bfc stored them raw,
  sep:replay.py:89)

**sac_chunked/sac_chunk_agent.py / qc_agent.py** — the four training
details, all verified by reading both sides:
1. **Weight init**: 8722bfc used PyTorch's default `nn.Linear` init;
   f8d813e applies Xavier-uniform + zero bias to every Dense layer
   (`_reference_init`), the reference's `variance_scaling(1.0, 'fan_avg',
   'uniform')`.
2. **Critic loss reduction**: 8722bfc summed per-head masked means
   (`sum((weight * sq[i]).mean() for i ...)`,
   sep:sac_chunk_agent.py:200) — num_qs× the reference's scale; f8d813e
   uses the exact mean over (heads, batch).
3. **Update structure**: 8722bfc stepped the critic FIRST, then computed
   the actor loss (whose Q term reads the critic,
   sep:sac_chunk_agent.py:303) against the UPDATED critic; f8d813e
   computes both losses from the same pre-update parameters and does one
   combined backward (the reference's single Adam over the summed loss).
4. **Dataset action clipping** (above).

The explore mechanism itself is byte-identical between the two Sep
commits: `diff` of wm/chunk_selector.py and tdmpc/agent.py across the
worktrees is empty (verified). The two commits differ in training math
only.

**The JAX engine matches f8d813e on all four** (read in code; proven
numerically against HEAD torch by E1–E9): Xavier init `nets.py`
qc_init_linear, exact-mean critic loss + combined update `qc.py`
qc_losses/qc_update, clipping `replay.py` prepare_offline, capacity rule
`jax_engine/replay.py:87`. So seeds 0 and 1 of the Sep evidence ran code
that differs from the kill test in those four details; seed 2 ran the
kill test's exact training math. Daniel's reading of the wandb export —
explore ahead in all three pairs — says the effect survived the change,
but only seed 2 is direct evidence for the kill test's training math
(verified only as far as his pasted description; the runs themselves I
cannot see).

---

## Part 2 — actual run configs from wandb (ground truth)

The sandbox's network policy blocks api.wandb.ai, and this session's
environment cannot be switched, so the pull runs on the pod.
`jax_engine/checks/pull_wandb_configs.py` (new) fetches
`api.run(...).config` for all six runs, records id / created_at / the
commit wandb stored, writes everything to JSON, and prints:
(a) keys where the six run configs disagree among themselves,
(b) a key-by-key diff against the kill-test config built by the repo's
own loader from the overrides given after `--`.

Status: **pending pod output.** Proof run below shows it gets past
argument parsing and the config load and fails only at the wandb network
call (the step that needs the pod).

---

## Part 3 — line-by-line: what the Sep explore arm executed vs what the kill test executes

The kill test's explore_v1 selector was restored FROM 8722bfc (commit
9328b1f), and the JAX engine is equivalence-checked against HEAD torch
(E1–E9, B1–B3, b1_env — recorded in JAX_PORT_REPORT.md). The selector
mechanism itself is therefore shared; the differences are in what feeds
it. Ranked by expected impact on what the explore arm executes:

### 3.1 The world model's training data: online_frac 0.5 is real in Sep seeds 0/1, silently uniform in the kill test — **largest identified difference**

- Both sides configure `tdmpc.online_frac: 0.5` (sep:configs.yaml:159,
  HEAD configs.yaml same).
- Sep 8722bfc: capacity = dataset + 1M + 1 (sep:experiment.py:211), so
  the online region `[offline_size, size − span]` exists and grows;
  `_starts` (sep:replay.py:121-139) draws 50% of every MODEL window batch
  from genuinely online rows. **Read in code.**
- Kill test (and f8d813e): capacity = max(2M, 3M + 1) = 3,000,001; the
  cursor starts at 3M, wraps to 0 after one add, so `[offline_size,
  size − span]` is empty forever and `_starts` silently falls back to
  uniform (jax_engine/replay.py:15-17 documents it; f8d813e `_starts` is
  the same code as 8722bfc's — the capacity, not the sampler, changed).
  Uniform means the model's online share ≈ t/3M: 0.7% at 20k online
  steps, 14% at 500k. **Read in code.** This is the ring-buffer KNOWN
  ISSUE recorded in JAX_PORT_REPORT.md — what is new here is that the
  Sep seed-0/1 runs did NOT have it.
- Why it matters: the config's own comment (sep:configs.yaml:153-158)
  says this sampling is what makes disagreement fall on visited states —
  "that fall is what turns 'visited' into 'not novel'". The candidate
  disagreement d_i is measured at the arm's CURRENT state; with ~0%
  online windows the model barely trains on such states, so d_i anneals
  far slower where the arm actually goes. d_ref shifts too (it is
  measured on the same window batches the update consumed,
  sep:tdmpc/agent.py:381-382 / wm.py:118), but as a global average it
  cannot restore the per-state pattern "visited = low disagreement" that
  the 50% online sampling produced in Sep seeds 0/1. Changes what the
  explore arm executes: **yes**.
- Counter-evidence to weigh: Sep seed 2 (f8d813e) ran with the SAME
  fallback as the kill test, and Daniel's export reading has explore
  ahead there too. One seed.

### 3.2 d_ref training during the offline phase

- Sep: `model.update` ran every 2 steps through the ENTIRE 1M-step
  offline phase (sep:experiment.py:271-272), and
  `update_novelty_reference` ran unconditionally inside it
  (sep:tdmpc/agent.py:381-382; with 4 dyn heads var0 is never None). At
  online start, d_ref was a converged EMA (0.99/0.01 per update, ~500k
  offline updates). **Read in code.**
- Kill test: the shared offline phase runs arm=control → beta 0 →
  `track_novelty=(beta > 0)` is False (run.py:321, :352) → the EMA stays
  at its init 1e-8 in engine_offline.ckpt. The explore branch then:
  - steps 1–4999 (≈ first 1000 decisions): no training yet
    (start_training 5000), so ema = 1e-8 → ratio = d/1e-10 is huge →
    nu = nu_cap = 1 for EVERY candidate → the bonus adds the same
    constant `beta·g·sigma_Q` to all 16 scores → **argmax unchanged
    from the critic's** (picks are control-identical; bonus_mean logs
    nonzero, pick_changed logs 0). **Read in code** (select.py
    explore_bonus; ties cannot occur from adding a constant).
  - first WM update at step 5000: the EMA snap rule (`ema>1e-8 ? EMA :
    d`, sep:tdmpc/agent.py:440-441, jax wm.py:118-… same rule) sets ema
    to the current replay-window disagreement of the fully-trained WM in
    one update, then converges (0.99/0.01, ~460 updates ≈ 920 env
    steps). **Read in code.**
- Net: the kill test's explore branch has no trained d_ref for its first
  5000 online steps but also takes no bonus-changed picks in them; after
  ~6k steps its d_ref tracks the same measure Sep's did. Real difference,
  bounded, direction unclear. Changes what the explore arm executes:
  **yes, for roughly the first 6k of 500k online steps** (plus whatever
  the different EMA history contributes afterwards).

### 3.3 Eval protocol touches collection in Sep, not in the kill test

- Sep: evals run ON THE COLLECTION ENV (same object) every 10k online
  steps, 20 episodes; afterwards the loop resets the env, zeroes the
  episode return (the interrupted episode is never reported to the
  bandit) and calls begin_episode — a fresh bandit arm
  (sep:experiment.py:379-384; eval episodes also consume the env's RNG
  stream). Offline-phase evals every 10k also touch the env
  (sep:experiment.py:283-285). **Read in code.**
- Kill test: evals run on separate eval-env processes; collection is
  never interrupted; the bandit sees only naturally finished episodes
  (run.py run_eval; run_online :765). Eval cadence also differs: every
  50k online steps, 50 episodes (kill launch) vs every 10k, 20 (Sep).
  **Read in code / verified (launch commands).**
- Effect: Sep's bandit redraws its arm at every eval boundary and its
  window mixes truncated-episode history differently; episode length
  distribution near eval boundaries differs. Changes what the explore
  arm executes: **yes** (bandit cadence), size unknown.

### 3.4 Separate offline phases per arm (Sep) vs one shared offline + branches (kill test)

- Sep: each run did its OWN 1M-step offline phase with its own RNG
  stream. The wm_explore run interleaved WM updates with QC updates, and
  both draw from the same `np.random.default_rng(seed)` and the global
  torch RNG — so the explore run's QC policy saw different batches and
  different init-noise consumption than the combined run's from the very
  first step. At online start the two arms' QC weights were NOT equal.
  **Read in code** (sep:experiment.py:193-194, :266-288; one `rng` object
  shared by sample_chunks and sample_model_windows).
- Kill test: both branches load the identical engine_offline.ckpt; arms
  differ in beta only, and both train the same WM online, so their QC
  batch streams stay identical too. **Read in code** (run.py branch mode).
- This is a deliberate improvement (a cleaner pairing), but it means the
  Sep "pairs" carry arm-uncorrelated offline-training luck that the kill
  test eliminates. Changes what the explore arm executes: the mechanism
  no, the realized runs yes.

### 3.5 Sep's combined arm trained NO world model; the kill test's control branch trains one

- Verified in code: sep:arms/combined.py:6 ("No learned model anywhere"),
  Arm.build_model returns None (sep:experiment.py:106-107), model_update
  returns {} (:126-127).
- Kill test: control branch trains the identical 4-head WM (only beta=0
  differs), so the branches' RNG and replay-sampling streams match.
  No gradient flows from the WM to the QC nets on either side (separate
  parameters; read in code). Compute differs, behaviour of the QC policy
  does not — except through batch-draw streams, which the kill test
  deliberately equalizes.

### 3.6 Training-math deltas for seeds 0/1 only (the f8d813e four)

Covered in Part 1: init, critic-loss scale, update ordering (actor's Q
term against post-step critic), no dataset-action clip, no-evict
capacity. These make seeds 0/1's OFFLINE policies and their whole
training trajectories differ from the kill test's in ways seed 2's do
not. Changes what the explore arm executes: indirectly (different
policy/critic weights throughout), for 2 of the 3 Sep pairs.

### 3.7 Replay content late in training

Kill test wraps: by 500k online steps, ~500k of the 3M offline rows have
been overwritten (uniform QC batches then hold ~17% online rows, and the
earliest-dataset rows are gone). Sep 8722bfc never evicted. Same
reference-rule change as 3.1 seen from the QC side; chunk.online_frac is
0.0 everywhere so QC sampling is uniform on both sides. **Read in code.**

### 3.8 Identical on both sides (checked line against line)

| component | Sep (8722bfc) | kill test (JAX) | evidence |
|---|---|---|---|
| bonus formula (spread, use_rel_unc off) | sep:wm/chunk_selector.py:339-359 | select.py explore_bonus :40-66 | read in code; E5 numeric |
| novelty = 4-head path disagreement, 'mean', path, rollout_chunks 1, nu_cap 1 | sep:tdmpc/agent.py:243-265, configs | wm.py path_disagreement :104 | read in code; E5 |
| d_ref measure (ref_mode rollout, same path function on replay windows, EMA 0.99/0.01, snap-at-first) | sep:tdmpc/agent.py:416-443 | wm.py update_novelty_reference :118 | read in code; E-checks |
| sigma_Q = population std of the 16 critic scores | sep:chunk_selector.py:348 | select.py :57 | read in code; E5 |
| bandit (UCB window 40, c 1.0, mean/range + c·sqrt(2 ln N / n_k), untried order exploit-then-explore, initial arm explore) | sep:chunk_selector.py:181-208 | wm/episode_bandit.py + jax EpisodeBandit (select.py:82) | read in code; E6 1000/1000 |
| progress_gate: INERT in both (controller='bandit' returns before the gate math; gate property returns the bandit arm) | sep:chunk_selector.py:133-135, :210-214 | engine gates = bandit.gate | read in code |
| eval scores bonus-off (eval_mode / collecting=False) | sep:chunk_selector.py:282 | engine.py make_select_fn | read in code; mirror check |
| WM cadence: every 2 steps, batch 256, horizon 5, same losses/coefs | sep:configs.yaml tdmpc block == HEAD's (git diff shows zero tdmpc changes) | run.py train_updates :396 | verified (diff) |
| QC cadence: 1 update/step, utd 1, start_training 5000, batch 256 | sep:experiment.py:353-364 | run.py :761, train_updates | read in code |
| decision cadence: new chunk when pos ≥ chunk_len, reset at episode end, chunk executed open-loop | sep:experiment.py:316-320, :345 | run_online | read in code |
| env action map, env seeding (reset(seed), action_space.seed) | sep:experiment.py:204, :291, :322 | run.py _env_worker / run_online | read in code |
| random-action seeding path inactive (offline_steps > 0) | sep:experiment.py:310 | not ported (inactive) | read in code |

### 3.9 Framework/RNG residuals (recorded, not gated)

Sep ran compiled torch with TF32 matmuls (`torch.set_float32_matmul_precision('high')`,
sep:experiment.py:192); the engine runs XLA. The B1 ruling covers this
class (reported residual ~1e-3 scale per update half on GPU, same-width
cancellation between arms). RNG stream layout differs entirely (one
shared np generator + global torch RNG vs per-purpose fold_in streams) —
per-run stochasticity, not a mechanism change. **Read in code / verified
(B1 numbers from the pod run Daniel pasted).**

### 3.10 Budget: the Sep separation window sits mostly PAST the kill test's online budget

From Daniel's reading of the export (quoted, not re-derived): discovery
~1.0–1.1M TOTAL steps in both arms ("discovery matched"), explore pulls
ahead between 1.45M and 1.8M, both ~0.9–0.97 by 2M. With 1M offline,
that is: discovery at 0–100k ONLINE steps, separation at 450k–800k
ONLINE steps. The kill-test branches run 500k online steps, and its
ALIVE criterion is **earlier discovery** (≥5/6 seeds, mean paired
diff ≤ −100,000 steps). Two consequences, flagged for a decision, not
acted on:
1. The separation the Sep runs show (success-rate consolidation at
   450k–800k online) mostly lies beyond the 500k-online horizon.
2. The Sep runs, as described, do NOT show earlier discovery — they show
   equal discovery and faster consolidation. The kill test's ALIVE
   criterion tests a claim the Sep-16 evidence never made.
Label: the step arithmetic is verified against sep:configs.yaml +
COMMANDS.txt; the wandb curve description is Daniel's, unverified by me.

---

## Part 4 — the controlled 20k-step check (tooling + commands)

Goal: branch the SEP CODE (8722bfc, PyTorch) and the JAX engine from the
SAME kill-test offline checkpoint and compare the explore mechanism's
per-decision behaviour over the first 20k online steps: pick_changed
(with denominator), the novelty distribution, d_ref, sigma_Q, bandit
choices. Distributional, not bitwise: the engines draw candidate noise
from different RNG streams by construction.

New tools (this branch, all proof-run locally — outputs below):
- `jax_engine/checks/ckpt_to_sep_torch.py` — one seed of the stacked
  engine checkpoint → Sep torch format (`chunk_offline_seedK.pt` =
  state_dict_all; `model_offline_seedK.pt` = {'net': ...}). Trained
  weights round-trip asserted bitwise ('bins' is a constant the torch
  constructor rebuilds). NOT portable, printed loudly: Adam moments,
  RunningScale (restarts at 1.0), novelty EMA (Sep format has no slot;
  the script REFUSES a checkpoint whose ema ≠ 1e-8 — the control-offline
  checkpoint holds exactly 1e-8, so nothing is lost).
- `jax_engine/checks/sep_online_probe.py` — replicates the 8722bfc
  online loop verbatim from the worktree's own code (its agent_update,
  its arm, its replay; citations in the docstring), loads the converted
  checkpoints, logs one CSV row per decision (selector pop_stats drained
  per decision + live d_ref + bandit arm). Eval interruptions are NOT
  replicated (the JAX branch has none in 20k steps); `--interrupt-every`
  exists for a sensitivity check.
- JAX engine decision log — `JAX_ENGINE_DECISION_LOG=1` makes run_online
  write `seedK/decision_log.csv` (step, decision, idx, crit_idx,
  pick_changed, bonus_mean, sigma_q, d_mean, d_ref, ratio_mean, nu_mean,
  nu_max, nu_frac_active, nu_frac_saturated, bandit_arm). Log-only: the
  selection outputs gained diagnostic fields, nothing reads them back;
  E5/E7/E9 re-run after the change (results below). Default off, so the
  running pod processes and future launches are unaffected unless the
  env var is set.
- `jax_engine/checks/compare_probe.py` — reads both logs, prints the
  aligned per-metric summaries (pick_changed rate with denominator,
  novelty mean/p10/p50/p90, d_ref first/last/min/max + first-vs-last
  quarter, sigma_Q, bandit explore-fraction and switch count).

Known, stated limitations of the controlled check:
- Adam moments and RunningScale are not portable into the Sep format:
  the torch probe restarts both, the JAX branch restores them. Affects
  the training trajectory mildly from the first update; the selection
  math at step 0 is identical.
- The Sep probe's loop matches the kill-test branch protocol (no eval
  interruptions), NOT the Sep real runs' protocol — 3.3 is measured by
  the `--interrupt-every 10000` variant if wanted, not by default.
- The 8722bfc probe carries that commit's training math (the f8d813e
  four, 3.6), so its 20k trajectory differs from the JAX branch for two
  reasons at once: engine and training details. Selection at step 0 is
  identical either way (same weights). To isolate, the same probe runs
  unchanged against a f8d813e worktree (its selector/wm code is
  identical to 8722bfc; only the five Part-1 files differ) — optional
  command below.
- 20k steps covers the d_ref warm-up (3.2) and early novelty behaviour;
  it cannot show 3.1's slow divergence at 100k+ steps, and nothing at
  20k measures the 450k+ separation window (3.10).

### Local proof runs (sandbox, CPU, stand-in dataset — local test, not a result)

Every pod command above was run in the sandbox in the same form, with
tiny counts (a 2-seed 8-step offline checkpoint from the stand-in
dataset, 60 online steps, start_training=10 so the update path runs).
All verified — outputs quoted from the scripts' own stdout/files:

**Converter** (`ckpt_to_sep_torch.py --ckpt .../engine_offline.ckpt
--seed 0 --out ...`):

    checkpoint seeds [0, 1]; converting seed 0 (index 0)
    NOT ported (no slot in the Sep checkpoint format): Adam moments; RunningScale.value=1.0; novelty ema=9.99999993922529e-09 (Sep load restarts it at 1e-8)
    dims: obs 46, action 5, chunk_len 5, dyn heads 4
    round trip: bitwise OK (qc + wm params; bins is a constant rebuilt by the torch constructor)
    wrote /workspace/explore_diff_proof/sep_ckpts/chunk_offline_seed0.pt
    wrote /workspace/explore_diff_proof/sep_ckpts/model_offline_seed0.pt

(obs 46 is the stand-in dataset's dim; the official one differs — the
converter derives dims from the checkpoint.)

**Sep probe** (60 steps, 8722bfc worktree code, CPU):

    done: 60 steps, 12 decisions, 0 episodes -> /workspace/explore_diff_proof/sep_probe_seed0.csv

First CSV rows (they demonstrate 3.2's mechanism directly — ratio ~3.5e5
with nu saturated while ema=1e-8, then d_ref snaps at the first WM
update and nu drops; pick_changed 0 throughout, first episode's bandit
arm is exploit, as the untried-first rule dictates):

    step,decision,d_ref,bandit_arm,pick_changed,sigma_q,novelty_mean,disagreement_ratio,...
    0,0,1e-08,0,0.0,0.0245,1.0,352539.47,...
    5,1,1e-08,0,0.0,0.0160,1.0,353098.34,...
    10,2,0.003563833,0,0.0,0.0293,0.0,0.8294,...

**JAX branch probe** (same tiny checkpoint, `JAX_ENGINE_DECISION_LOG=1`,
60 steps, 2 seeds): 12 decisions per seed logged; the same signature
from the same checkpoint:

    step,decision,idx,crit_idx,pick_changed,bonus_mean,sigma_q,d_mean,d_ref,ratio_mean,...
    0,0,6,6,0,0.0,0.0204,0.003525,9.99999994e-09,352534.0,...
    10,2,13,13,0,0.0,0.0255,0.002877,0.003534080,0.8141,...

**compare_probe** on the two logs: both engines report pick_changed
0/12, nu saturated on the first 2 decisions then 0, d_ref
1e-8 → snap → 3.56e-3/3.53e-3 (torch/JAX) ending 3.06e-3/3.09e-3 after
50 more steps, bandit exploit-first. (60 CPU steps on stand-in data:
a plumbing proof, not a result.)

**wandb pull**: the exact pod command run locally prints
`kill-test config loaded: 123 keys (overrides: [...])` and then stops
with `wandb.errors.errors.UsageError: No API key configured.` —
argument parsing and the config load work; the wandb step needs the
pod's login (the sandbox blocks api.wandb.ai and holds no key).

**Equivalence re-checks after the logging change** (the selection
function gained log-only outputs; three unpack sites updated), re-run
locally (sandbox CPU):

    E5 selection equivalence, 200 decisions, 16 candidates each, identical noise:
      control/eval path (beta 0): 200/200 indices match
      explore path (beta 1, g 1): 200/200 indices match
      explore bonus values: worst rel diff 0.001154 (vs the decision's max |bonus|)
    E5 PASSED: both paths at >= 198/200

    B1 (env half): selected candidate index identical: 10/10 decisions
      max abs diff over actions and stored transitions: 0.000e+00
    B1 (env half) PASSED per the 2026-12-11 ruling

    E8: beta-0 explore vs control over 50 decisions x 6 seeds: 300/300 identical (index == critic argmax, chunks bitwise)
    E9: save at 50, load, continue to 100 vs uninterrupted: bitwise identical
    B1 (update half): 300 updates: max param rel diff 0.000197 -- the known width-compilation residual, reported not gated per the 2026-12-11 ruling (sanity ceiling 1e-2)
    B2: perturbing seed 0's batch at update 5: seed 1 bitwise unchanged: True; seed 0 changed: True
    B3: jit cache sizes -- qc_step: 2, wm_step: 2
    E8, E9, B1(update half), B2, B3 PASSED

A tiny branch run with a forced eval also exercised the eval path's new
unpack: eval_log.csv written normally, coherence nonzero (0.100514 on
the 60-step stand-in run).

**f8d813e probe variant** (the optional 3b isolation command, same tiny
form against /home/user/sep_f8d813e):

    done: 60 steps, 12 decisions, 0 episodes -> /workspace/explore_diff_proof/sep_probe_f8d_seed0.csv

with the same first-row signature (ratio ~3.5e5 saturated at ema=1e-8,
exploit-first bandit arm).

---

## Part 5 — summary of differences, ranked

| # | difference | affects what the explore arm executes? | applies to | label |
|---|---|---|---|---|
| 1 | model-window online_frac: real 50% (Sep s0/s1) vs silent uniform fallback (kill test, Sep s2) | yes — novelty annealing on visited states | s0/s1 vs kill test | read in code |
| 2 | d_ref: trained through offline (Sep) vs ema=1e-8 at branch, snap at step 5000 (kill test) | yes, bounded ≈ first 6k online steps; picks provably unchanged during full saturation | all seeds vs kill test | read in code |
| 3 | eval interrupts collection + redraws bandit arm every 10k (Sep) vs never (kill test) | yes — bandit cadence, episode distribution | all seeds | read in code |
| 4 | separate per-arm offline (unequal weights at online start) vs shared ckpt branches | realized runs yes, mechanism no | all seeds | read in code |
| 5 | f8d813e four training details (init, critic-loss scale, update order, action clip) + capacity | indirectly, whole trajectory | s0/s1 only | verified (diff) |
| 6 | ring wrap overwrites offline rows late (kill test) vs never (s0/s1) | late online phase | s0/s1 | read in code |
| 7 | eval cadence/episodes: 10k/20 (Sep) vs 50k/50 (kill) | eval measurements only (and 3.3) | all | verified |
| 8 | online budget 1M (Sep) vs 500k (kill); Sep separation at 450k–800k online; Sep discovery NOT earlier, only consolidation | changes what the kill test can see, not what the arm does | design | verified arithmetic / Daniel's curve reading |
| 9 | combined arm: no WM (Sep) vs control trains WM (kill) | no (compute + stream pairing only) | all | read in code |
| 10 | framework (compiled torch TF32 vs XLA), RNG stream layout | per-run noise; B1-class residual | all | verified (B1) / read in code |

No fixes have been made. Items 1–3 are candidate fixes ONLY after Daniel
reads this; item 1 interacts with the ring-buffer KNOWN ISSUE already
recorded in JAX_PORT_REPORT.md.

---

## Pod commands (in order; nothing launched from here)

All from `/workspace/SAC-with-Action-Chunks-and-World-Model` after
`git pull` on `jax-engine`. Each command was proof-run in the sandbox in
this exact form (tiny counts / stand-in data); outputs quoted in Part 4.

```bash
# 0) worktree of the Sep commit (shares the .git store, touches nothing)
git worktree add /workspace/sep_8722bfc 8722bfca39b20acdb4aa3bc0935af241d412fdb4

# 1) Part 2: pull the six wandb run configs + diff vs the kill config
/workspace/jax_venv/bin/python jax_engine/checks/pull_wandb_configs.py \
  --out /workspace/explore_diff/wandb_sep16_configs.json -- \
  --general.env_name=cube-triple-play-singletask-task4-v0 \
  --general.num_offline_steps=1000000 --general.num_online_steps=500000 \
  --general.eval_every=50000 --general.eval_episodes=50 --general.save_every=100000

# 2) convert the shared offline checkpoint, seed 0 (JAX venv, CPU torch)
/workspace/jax_venv/bin/python jax_engine/checks/ckpt_to_sep_torch.py \
  --ckpt /workspace/explore_kill/offline/engine_offline.ckpt --seed 0 \
  --out /workspace/explore_diff/sep_ckpts

# 3) Sep torch probe, 20k online steps from that state (training venv, GPU)
python jax_engine/checks/sep_online_probe.py --repo /workspace/sep_8722bfc \
  --chunk-ckpt /workspace/explore_diff/sep_ckpts/chunk_offline_seed0.pt \
  --model-ckpt /workspace/explore_diff/sep_ckpts/model_offline_seed0.pt \
  --steps 20000 --out /workspace/explore_diff/sep_probe_seed0.csv \
  --seed=0 --general.env_name=cube-triple-play-singletask-task4-v0 \
  --general.num_online_steps=20000

# 3b) OPTIONAL isolation: the same probe against the f8d813e worktree
#     (kill-test training math, Sep engine) — same command with
#     git worktree add /workspace/sep_f8d813e f8d813e38c16836b1a865a41f46ad626d2b3c00a
#     --repo /workspace/sep_f8d813e and a different --out name.

# 4) JAX engine, explore_v1, same checkpoint, 20k online, decision log on
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_deterministic_ops=true \
JAX_ENGINE_DECISION_LOG=1 /workspace/jax_venv/bin/python train_jax.py \
  --arm=explore_v1 --seeds=0,1,2,3,4,5 \
  --load=/workspace/explore_kill/offline/engine_offline.ckpt \
  --general.env_name=cube-triple-play-singletask-task4-v0 \
  --general.num_offline_steps=1000000 --general.num_online_steps=20000 \
  --general.eval_every=50000 --general.eval_episodes=50 --general.save_every=100000 \
  --general.wandb_mode=disabled \
  --general.out_dir=/workspace/explore_diff/jax_probe

# 5) compare
/workspace/jax_venv/bin/python jax_engine/checks/compare_probe.py \
  --sep /workspace/explore_diff/sep_probe_seed0.csv \
  --jax /workspace/explore_diff/jax_probe/seed0/decision_log.csv \
        /workspace/explore_diff/jax_probe/seed1/decision_log.csv
```

Notes: the `--` overrides in (1) are the kill-test branch launch as I
delivered it (recovered verbatim from this session's own transcript) —
if the actual launch used different flags, put those after `--` instead,
and cross-check env/budgets against
/workspace/explore_kill/offline/run_info.json. (2)–(5) need
`engine_offline.ckpt`, i.e. the resumed offline phase must have
finished; step 3 takes roughly 20k × ~70 ms ≈ 25 min on the pod
(assumed from the bench's 705.8 s / 10k torch online; the probe skips
evals), step 4 ≈ 20k × ~120 ms ≈ 40 min for all 6 seeds (assumed from
jax6 online bench). Neither touches /workspace/explore_kill. The probe
can be repeated per seed by changing `--seed`, `--chunk-ckpt/--model-ckpt`
(converter `--seed K`) and the output name.

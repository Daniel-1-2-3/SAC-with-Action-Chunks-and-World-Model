# FAST ENGINE REPORT

Branch: `fast-engine` · last code commit: `591ac78` (this report is the
one commit after it)
All checks: PASS — R1, S1, S2, C1, V1, V2, T1, T2, E1 (exact,
bit-identical checkpoints), E2 (statistical), plus the 28-test fast suite;
no GPU here, so the brief's speed targets are untested (section 4 is
CPU-labeled only).

**This container has NO GPU** (4 CPU cores, 15 GB RAM). Everything below —
all equivalence checks, end-to-end comparisons and timings — ran on CPU.
**No speed claims are made**: the engine was built for the GPU (stacked
seeds, one compiled update, GPU replay, CUDA-graph-friendly step), and CPU
timings say nothing about GPU throughput. The CPU timings in section 4 are
reported only to show the engine runs and roughly where its CPU time goes.

Use it on a pod:

```
git fetch origin && git checkout fast-engine && git reset --hard origin/fast-engine
```

## 0. Headline

- Seeds batched into one stacked model (`--engine.seeds=0,1,2`), the whole
  QC-FQL update and the whole world-model update each compiled as one
  function, replay on device tensors, worker-process environments, parallel
  evaluation of all seeds × episodes.
- Every exactness check passed on CPU: R1 (replay, exact), S1/S2 (agent,
  ≤1e-5 relative; seeds leak-free bit for bit), C1 (full step, eager
  2.3e-06, compiled 7.3e-05), V1 (evaluation, statistically equivalent over
  200 episodes/engine), V2 (collection, exact step for step), T1 (tree,
  exact on shared inputs), T2, E1 exact-equality PASS — seed 0 of the
  3-seed run equals the 1-seed run bit for bit (0 of 5,901 logged values
  mismatch, final checkpoints bit-identical), E2 statistical PASS — old
  and fast tree arms track each other on every compared curve (section 3).
- Headline speed numbers: none — no GPU on this machine (see top).

## 1. Stage 0 profiles (CPU, non-representative)

py-spy flamegraphs (saved outside the repo):

- `/workspace/profile_old_combined.svg` — old `train_combined.py`,
  2,000 offline + 2,000 online steps, CPU.
- `/workspace/profile_old_tree.svg` — old `train_tree_explore.py`
  (`--tree.bandit=False`), 2,000 offline + 2,000 online steps, CPU.

Shares of total wall time (py-spy samples through the named frames). On a
GPU these shares would look different — GPU work surfaces where Python
waits (`.item()`, `.cpu()`, `torch.as_tensor`) — but on this CPU-only box
the samples sit inside the actual compute, so the table is a CPU compute
breakdown, interpreted as such:

| where | old combined | old tree |
|---|---|---|
| QC policy/critic update (`agent_update`, target computation included) | ~95% | ~18% |
| world-model update (`TDMPC2Model.update`) | — | ~68% |
| proposer update | — | ~3.6% |
| trust reference measurement | — | ~4.4% |
| environment stepping during collection | ~0.9% | ~0.2% |
| choosing actions (selector) | ~1.2% | ~0.2% |
| evaluation | ~2.1% | ~0.3% |
| everything else (logging, replay bookkeeping, startup) | remainder | remainder |

The lesson for this machine: the update dominates utterly, which is what
stages 2–3 batch and compile. On the GPU, Daniel's reference numbers
(combined 233 s / tree 478 s per 10k offline steps while sharing the GPU)
say the same thing: the tree engine's extra cost is model updates, not the
tree search. The `torch.profiler` per-operation pass was skipped: with no
GPU there is no kernel timeline to attribute, and the py-spy shares already
answer the stage-0 question for CPU; noted as a deviation.

## 2. Files

New files (every old file is byte-identical: `git diff 385a1e6 --
sac_chunked tdmpc wm arms helpers train_combined.py train_tree_explore.py
train_tree_switch.py` is empty — verified, see section 3):

- `fast/replay.py` — the old `ChunkTransitionReplay` on device tensors, per
  seed: shared offline region, per-seed online regions with exact ring
  semantics (a patch overlay handles ring-wrap into the offline region),
  `sample_chunks` / `sample_model_windows` / `sample_reward_windows` with
  the old pooling reproduced bit for bit, per-seed generators.
- `fast/agent.py` — the QC-FQL agent with all seeds stacked
  (`stack_module_state` + `functional_call` under `vmap`); old losses per
  seed summed over seeds; critic freezing replaced by detached-parameter
  calls; per-seed gradient clipping helper; old-format per-seed checkpoints.
- `fast/step.py` — the whole QC-FQL update (sample → targets → losses →
  backward → optimizer steps → target update) as one function, compiled
  with the mode ladder; randomness drawn outside from per-seed generators.
- `fast/envs.py` — worker-process environments over pipes (spawn), batched
  reset/step/render for any subset of workers.
- `fast/evaluate.py` — parallel evaluation of all seeds × episodes in
  waves; per-episode deterministic environment seeds AND per-episode
  candidate-noise generators, so evaluation never consumes training
  randomness; old success/coherence/return semantics.
- `fast/experiment.py` — the old training protocol in lockstep over seeds
  (offline → online, `start_training`, seed steps, per-seed episodes and
  chunk positions, evaluation interrupting training), per-seed wandb runs
  or `metrics.jsonl`, per-seed output folders with the old files.
- `fast/arms.py` — `FastSelector` (critic best-of-N with the old per-seed
  statistics), `FastCombinedArm`, `FastTreeExploreArm`, `FastTreeSwitchArm`,
  and the per-seed port of `tdmpc/diagnostics.py model_report`.
- `fast/tree.py` — stacked TD-MPC2 world model (old `tdmpc/model.py`
  networks as stacking templates, functional forwards over the stacked
  tensors, randomness injected per seed), stacked proposer, per-seed visit
  memory, the compiled model step, and the batched tree / switch selectors.
- `fast/configs_engine.yaml` — the `engine:` block (`seeds`,
  `compile_mode`, `env_workers`); the old `configs.yaml` is read unchanged.
- `fast_combined.py`, `fast_tree_explore.py`, `fast_tree_switch.py` — entry
  points, same configs and CLI overrides as the old scripts.
- `tests/fast/test_replay.py`, `test_agent.py`, `test_step.py`,
  `test_collection.py`, `test_tree.py` — checks R1, S1, S2 (world model
  included), C1, V2, T1, T2.
- `tests/fast/check_v1_evaluation.py` — the V1 standalone checker.
- `tests/fast/analyze_e1.py` — the E1 analysis script.

## 3. Check results

Old files byte-identical at the final commit:
`git diff 385a1e6 -- sac_chunked tdmpc wm arms helpers train_combined.py
train_tree_explore.py train_tree_switch.py` → empty. Verified at the last
code commit (`591ac78`): the diff prints nothing and touches 0 files; the
report commit after it adds only this file.

- **R1 (replay, exact)** — PASS. With injected start indices, every output
  of `sample_chunks` equals the old buffer's `np.array_equal`-exactly, in
  distribution, at episode boundaries, in each seed's online region, across
  a ring wrap into the offline region, and under the `online_frac` split.
  The old pooling's accumulation order is replicated, so pooled rewards are
  bit-identical, not just close.
- **S1 (agent single-seed equivalence)** — PASS. One update: all losses,
  gradients and post-update parameters within 1e-5 relative (per tensor:
  max abs diff / tensor's max magnitude — a per-element relative measure is
  dominated by float32 reduction-order noise on near-zero elements). 50
  consecutive updates: parameters within 1e-4 (measured 6.3e-07). Acting
  and best-of-16: same candidates, scores and pick. Compiled: same checks
  pass; largest difference 7.3e-05 (see C1).
- **S2 (seeds don't leak)** — PASS. Each seed of a 3-seed agent equals a
  1-seed agent to float tolerance; perturbing only seed 1's batch leaves
  seeds 0 and 2 bit-identical; per-seed clipping matches torch's rule per
  seed and never couples. The same test on the world model: 3 seeds equal
  three singles (≤1e-5 per tensor), and with the clip ACTIVE on every seed
  (clip norm far below the natural gradient norms) and seed 1's batch
  perturbed, seeds 0 and 2 stay bit-identical. (The brief's "huge loss"
  cannot explode this model's gradients — the two-hot losses clamp their
  targets into [vmin, vmax] — so clipping was triggered via the clip norm
  instead; the perturbation changes seed 1's gradient, the active clip is
  what could couple seeds.)
- **C1 (one full step)** — PASS. Against the old engine's whole
  `agent_update` with identical injected randomness: eager max relative
  difference 2.263e-06; compiled (CPU `'default'`) 7.327e-05; both under
  the 1e-4 bound.
- **V1 (evaluation)** — PASS. 200 episodes per engine on one fixed
  checkpoint: old sequential `eval_chunk_in_env` vs `evaluate_parallel` (4
  workers). Success rates with 95% binomial intervals overlap; identical
  mean episode length (1000); coherence is literally the same function in
  both engines (asserted on the function object and one recorded track).
  Output: `/workspace/e1/v1_check.log`.
- **V2 (collection)** — PASS. With a scripted policy and the same
  environment seed, the fast path (worker process + replay) reproduces the
  old loop's transitions step for step over 2,100 steps, two episode
  boundaries included (`np.array_equal` on every field).
- **T1 (tree, exact)** — PASS. 13 tests in `tests/fast/test_tree.py`: the
  plain path equals the combined selector and consumes identical per-seed
  randomness; `imagine_chunk`, terminal value and reward head match the old
  model (≤1e-6 abs on the old test's tolerance); unvisitedness matches the
  old memory exactly on identical contents; the trust cut zeroes everything
  the old one zeroes; on shared deterministic fakes the batched tree's
  reach, backup, pick, carried chunk and per-seed statistics equal the old
  `TreeSelector`'s (the old hand calculation included), for three stacked
  seeds at once; the switch's expected progress, broken promise, ranks and
  amounts equal the old `TreeSwitchSelector`'s on a scripted sequence;
  bandit behaviour unchanged; checkpoints round-trip bit for bit.
- **T2** — PASS. Amount 0 takes the plain path; `tree.beta=0` logs
  `select/tree_grown_frac` exactly 0.0 and grows nothing; eval never grows
  a tree (`select/eval_tree_grown` 0, no `tree_grown_frac`, carried stays
  cleared).
- **E1 (combined, end to end)** — PASS, exact. Setup: old
  `train_combined.py` twice at seed 0 (2,000 offline + 20,000 online,
  eval every 10,000 with 10 episodes, compile off), `fast_combined.py`
  with `--engine.seeds=0` and `--engine.seeds=0,1,2`, all four runs
  back-to-back on ONE machine (required — see section 7).
  (a) Old run-to-run spread: exactly 0 on every compared value — the old
  engine is fully deterministic on this CPU (see section 7).
  (b) Seed 0 of the 3-seed fast run vs the 1-seed fast run: 5,901 logged
  metric values across 42 shared keys, **0 mismatches**; both evaluation
  rows identical; final checkpoints **bit-identical**. This took the two
  rounding fixes described in section 7 (commits `8fda5f5`, `591ac78`).
  (c) Fast-vs-old curve gap (different RNG streams by design, so gaps are
  chaos-dominated, reported against each curve's own scale):
  `diagnosis/critic_q_real` 0.6%, `sac/actor_loss` 0.6%,
  `sac/bc_flow_loss` 8.3%, `sac/distill_loss` 11.8%, and
  `sac/critic_loss` 74.7% — the critic TD loss is the spikiest curve in
  the old engine too, and a 1-ulp divergence grows to O(1) relative
  differences on it within a few thousand chaotic updates; the value
  curves (0.6%) are the meaningful comparison. Both engines' evaluations
  agree on substance (return −3000, success 0 at this run length;
  coherence old 0.603/0.544 vs fast 0.652/0.607). Full output:
  `/workspace/e1/analysis.txt` (outside the repo). The brief's 200k+200k
  medium validation was skipped: no GPU and no reference outputs here
  (section 7).
- **E2 (tree arms, end to end)** — PASS (statistical; different RNG
  streams by design, so curves are compared, not values). Old
  `train_tree_explore.py` (seed 0, `--tree.bandit=False`) vs
  `fast_tree_explore.py --engine.seeds=0`, and old `train_tree_switch.py`
  vs `fast_tree_switch.py`, each 1,000 offline + 6,000 online steps
  (size deviation: section 7). Second-half means, old vs fast —
  explore: `wm/loss_consistency` 1.29e-4 vs 1.23e-4, `wm/loss_reward`
  0.1058 vs 0.1061, `wm/loss_value` 0.2122 vs 0.2121, `wm/loss_pi` 15.25
  vs 15.14, `wm/proposer_loss` 0.0261 vs 0.0266, `diagnosis/critic_q_real`
  −211.9 vs −212.5 (both std 20.1), `select/tree_grown_frac` exactly 1.0
  in both, `select/pick_changed` 0.128 vs 0.100, `select/reach_picked`
  1.65 vs 1.42 (stds ~0.5), `select/trusted_frac_d1..d4` exactly 1.0 in
  both, `wm/tree_drift_ratio_d1..d4` 0.73/1.09/1.42/1.71 vs
  0.75/1.13/1.48/1.79. Switch: `select/switch_stuck` 0.998 vs 0.996,
  `switch_expected_progress` 80.1±18 vs 78.0±16,
  `switch_broken_promise_rank` 0.032 vs 0.043, drift ratios within ~10%.
  `sac/critic_loss` is the noisiest curve (second-half 1.93±1.09 vs
  2.79±2.73) — single-seed, 6k online steps, chaos-dominated. Full
  side-by-side outputs: `/workspace/e2/analysis_explore.txt`,
  `/workspace/e2/analysis_switch.txt` (outside the repo).

## 4. Speed (CPU only — NOT the brief's GPU numbers)

No GPU exists on this machine, so the table the brief asks for (seconds
per 10,000 steps on the GPU, against the 233 s / 478 s references) cannot
be produced here. The numbers below are CPU wall-clock on this container's
4 cores, each run executed sequentially with nothing else heavy on the
machine, 1,000 steps per phase. "online Δ" is (offline+online run) minus
(offline-only run), which cancels the startup cost; the offline-only
column still includes startup (~25–40 s), so it overstates the pure
offline step cost. They are reported for completeness only — the engine's
batching is designed to win on a GPU, where one stacked kernel over S
seeds costs far less than S kernels; on a CPU the same arithmetic runs on
the same 4 cores whichever way it is batched, so CPU ratios say nothing
about the GPU speedup.

| run (1,000 steps/phase)      | offline-only | offline+online | online Δ | online Δ per seed |
|------------------------------|-------------:|---------------:|---------:|------------------:|
| old `train_combined.py`      |         54 s |           94 s |     40 s |              40 s |
| `fast_combined.py` 1 seed    |         73 s |          120 s |     47 s |              47 s |
| `fast_combined.py` 3 seeds   |        172 s |          292 s |    120 s |              40 s |
| old `train_tree_explore.py`  |        278 s |          522 s |    244 s |             244 s |
| `fast_tree_explore.py` 1 seed|        276 s |          462 s |    186 s |             186 s |
| `fast_tree_explore.py` 3 seeds|       663 s |        1,250 s |    587 s |             196 s |

Read per seed: on this CPU the fast engine already runs 3 seeds at the
old engine's per-seed cost (combined: 40 s/seed online, equal to old;
tree: 196 s vs 244 s, ~20% cheaper), i.e. the stacking overhead is zero
to negative even without a GPU, and a 3-seed study takes one machine
instead of three. Single-seed fast combined is slightly slower than old
(47 s vs 40 s online) from vmap/stacking overhead that the GPU is meant
to absorb. Timing runs executed at commit `8fda5f5`; the one later code
change (`591ac78`) only re-slices three logged statistics per decision
and is far below the run-to-run timing noise.

## 5. What compiled and what didn't

- Requested default mode: `reduce-overhead` (`fast/configs_engine.yaml`).
  On CUDA the ladder is `reduce-overhead` → `max-autotune-no-cudagraphs` →
  `default` → eager, falling back automatically when a mode raises at its
  first call; the active mode is recorded and printed at startup.
- On THIS machine there is no CUDA, so the graph modes do not apply and the
  ladder starts at `'default'`: both the agent step (`fast/step.py`) and
  the model step (`fast/tree.py FastModelStep`) compiled and ran with
  `'default'` (verified by C1-compiled and the model-step smoke; no
  fallback was taken). Whether `reduce-overhead` (CUDA graphs through
  torch.compile) holds on the GPU could not be exercised here.
- Manual `torch.cuda.CUDAGraph` capture (the brief's option 2) was NOT
  implemented: it cannot be validated without a GPU, and an untestable
  capture path is worse than the documented torch.compile ladder.

## 6. Bugs found in the old code (named, not fixed)

1. `sac_chunked/experiment.py`, the eval-interruption block in the online
   loop (`ep_return = 0.0` after `run_eval`, ~line 383): the discounted
   accumulators `ep_disc_return` / `ep_disc_pow` are NOT reset, so the next
   finished episode's `select/realized_disc_return` (and the optimism
   metrics built on it) mixes rewards from before the interruption. The
   fast engine reproduces this deliberately so diagnostics stay comparable
   (`fast/experiment.py`, noted in its docstring).
2. `sac_chunked/replay.py add()` (line 81): `self.size = max(self.idx,
   self.size)` — once the ring wraps, `idx` returns to 0 and `size` freezes
   at `capacity - 1`, so the last slot of a full ring is never counted and
   never sampled. Reproduced in `fast/replay.py` on purpose (`_size_floor`
   mirrors it) so sampling distributions match.

## 7. Decisions where the brief was ambiguous (one line each)

- No GPU on this container: everything was built and checked on CPU; no
  speed claims (stated at the top), CUDA ladder untestable beyond its code
  path.
- "1e-5 relative" (S1) read as per-tensor (max abs difference over the
  tensor's max magnitude); per-element relative measures are float32
  reduction-order noise on near-zero elements.
- Evaluation candidate noise comes from per-episode generators seeded by
  the same formula as the episode's environment seed — not from the
  training generators — because wave composition would otherwise change a
  seed's training stream and break E1's seed-0 exactness.
- Parallel evaluation cannot reproduce the old eval's starting states (the
  old loop re-resets ONE environment in sequence); episodes are seeded
  `1_000_000*(seed+1) + 1_000*eval_index + episode`, so V1/E-comparisons of
  success are statistical, not per-episode.
- `gymnasium`'s `AsyncVectorEnv` was not used (autoreset changes the
  protocol); plain worker processes over pipes keep the old reset/step
  semantics exactly.
- The world model's forwards are written directly against the stacked
  tensors (einsum per layer) instead of `functional_call`-in-`vmap`,
  because the old module forwards draw dropout and policy noise from the
  global RNG inside the forward; the old `tdmpc/model.py` modules remain
  the stacking templates, so checkpoint names and shapes are the old
  format with no converter needed (round-trip tested bit for bit).
- The world-model update's randomness (TD-target policy noise, random
  head pairs, dropout masks, prior noise) is drawn outside the compiled
  step from per-seed generators, in a fixed order — a different stream
  from the old engine's global RNG, by design, as with the agent.
- The old selector's per-decision tree timing becomes the timing of the
  batched tree call, accumulated to the seeds whose 50-decision counter is
  due (a per-seed wall time of a batched call is not defined).
- `wm/tree_drift_ratio_d*` vs `wm/tree_drift_d*`: emitted per seed; before
  a seed's first memory refresh its ratio is NaN and the raw drift key is
  used, as the old code switched on `typical_distance`.
- The old arm's `model_report` was ported per seed
  (`fast/arms.py fast_model_report`) with dedicated report generators, so
  eval-time diagnostics never consume training randomness.
- `general.model_ckpt` is honored by the tree arms (loaded into every
  seed), since the fast loop has no central loading hook.
- E1's old-engine pair ran seed 0 twice as written; the two runs matched
  EXACTLY — every compared metric value and both evaluations, spread 0 —
  so the old engine is fully run-to-run deterministic on this CPU and
  "within the old spread" is a vacuous criterion here. Section 3 therefore
  reports the fast-vs-old gap directly against each curve's scale instead.
- E2 ran at 1,000 offline + 6,000 online instead of 2,000 + 20,000: the
  old tree engine runs at roughly 0.5 s/step on this CPU and the full size
  would not finish alongside E1 and the timing runs; metrics are compared
  over the common range.
- Stage 0's torch.profiler pass was skipped (no GPU timeline to attribute);
  py-spy shares reported instead.
- The S2 world-model clipping test triggers the clip via a small clip norm
  (the two-hot losses saturate for huge rewards, see section 3).
- This container caps the shell's memory at ~13.4 GB: a 3-seed run's
  default evaluation pool (`engine.env_workers: 16` worker processes, each
  a spawned Python with torch+MuJoCo, ~0.75 GB) was OOM-killed, so the E1
  fast runs use `--engine.env_workers=4`. Evaluation numbers are
  independent of the pool size by construction (per-episode seeds and
  per-episode noise generators; V1 checked a 4-worker pool against the old
  sequential evaluator), and the 4-worker rerun reproduced the earlier
  10-worker run's evaluation results exactly.
- The logged metric scalars are re-reduced per seed OUTSIDE the vmapped
  update (commit `04a37b1`): reductions inside vmap run as batched kernels
  whose last-bit rounding depends on how many seeds are stacked, which
  never changes gradients (checkpoints stayed bit-identical) but made a
  seed's logged curves differ at the last float32 bit between 1-seed and
  3-seed runs.
- E1's exactness comparison requires all four runs on the SAME machine:
  this cloud container was restarted mid-sequence onto a different host
  (kernel v1252 → v1300), and PyTorch's CPU kernels pick SIMD paths per
  CPU, so runs from different hosts genuinely diverge (ulp-level forward
  differences amplified by 17k chaotic updates). All E1 runs reported in
  section 3 executed within one container lifetime.
- Selection scores candidates one seed at a time with fixed shapes
  (commit `8fda5f5`). The critic's batched forward rounds the last
  float32 bit differently depending on how many seeds share the call, so
  in a 3-seed run seed 0's candidate scores differed from its 1-seed run
  at the last bit from the first online decision — harmless until a
  near-tie argmax flipped (~step 13,900), after which a different chunk
  was executed and the runs genuinely forked (different data, different
  checkpoints). Per-seed fixed-shape scoring makes a seed's decisions
  independent of which other seeds are deciding; single-seed runs take
  the identical code path bit for bit, so the fix changed nothing for
  the S=1 runs (E1 fast-1-seed, both E2 fast runs) and only `e1_fast3`
  and the multi-seed online timing run were redone with it. A residual
  sibling (commit `591ac78`): the LOGGED per-decision statistics
  (`select/score_std` etc.) were still reduced over the (M, n) score
  batch, and `torch.std` over large, tightly clustered scores rounds one
  ulp differently with the row count, so they are now computed per (1, n)
  row — the exact kernel call a single-seed run makes. Training state was
  never affected by this one (checkpoints were already bit-identical).

## 8. Launch commands (task 4, 1M offline + 1M online, matching old runs)

```
OMP_NUM_THREADS=2 nohup python fast_combined.py --engine.seeds=0,1,2 \
  --general.env_name=cube-triple-play-singletask-task4-v0 \
  --general.num_offline_steps=1000000 --general.num_online_steps=1000000 \
  --general.run_name=t4_combined > t4_combined.log 2>&1 &

OMP_NUM_THREADS=2 nohup python fast_tree_explore.py --engine.seeds=0,1,2 \
  --general.env_name=cube-triple-play-singletask-task4-v0 \
  --general.num_offline_steps=1000000 --general.num_online_steps=1000000 \
  --general.run_name=t4_tree_explore > t4_tree_explore.log 2>&1 &

OMP_NUM_THREADS=2 nohup python fast_tree_explore.py --tree.depth=1 \
  --engine.seeds=0,1,2 \
  --general.env_name=cube-triple-play-singletask-task4-v0 \
  --general.num_offline_steps=1000000 --general.num_online_steps=1000000 \
  --general.run_name=t4_tree_depth1 > t4_tree_depth1.log 2>&1 &

OMP_NUM_THREADS=2 nohup python fast_tree_switch.py --engine.seeds=0,1,2 \
  --general.env_name=cube-triple-play-singletask-task4-v0 \
  --general.num_offline_steps=1000000 --general.num_online_steps=1000000 \
  --general.run_name=t4_tree_switch > t4_tree_switch.log 2>&1 &
```

Each process trains its three seeds in one stacked model and logs one
wandb run per seed, named `t4_<method>_s0`, `_s1`, `_s2` (the engine
appends `_s{seed}` to `--general.run_name` unless the name already ends
with that exact suffix). Checkpoints and `eval_log.csv` land per seed in
`runs/<run_name>/s{seed}/` (or `--general.out_dir`), in the old formats.

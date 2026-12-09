# Noise test — report

## 0. Summary

Branch: `noise-test` · last code commit: `c03bba6` (this report is
the one commit after it). Every check passed: R1–R3, C1 (before and after, both engines,
bit-identical), N1–N4, D1, S1 (with the measured floor below), L1, E1,
A1, syntax and `--help` on every entry point, and the CPU smoke runs.
**Nothing ran on a GPU**: this container has no GPU (4 CPU cores), so
every check and the pilot ran on CPU; the full collection and the 18
training runs are launched on the pod by the scripts below.

```
git fetch origin && git checkout noise-test && git reset --hard origin/noise-test
```

## 1. Files

New:
- `helpers/execution_noise.py` — the wrapper: executed action =
  clip(commanded + Gaussian(0, `noise.execution_sigma`), bounds), from its
  own generator (run seed + `noise.seed_offset`, plus a per-environment
  term in the fast engine); `info['executed_action']`; exact pass-through
  at sigma 0.
- `collect_noisy_data.py` — OGBench's `generate_manipspace.py` cube branch
  with the wrapper, explicit seeding, a completion-rate counter, and a
  targets SIDECAR per dataset (`...-targets.npz`, never part of the
  training npz): the plan waypoint the next action steers the effector
  toward, which cube the oracle is placing, and that cube's destination.
- `measure_luck.py` — open-loop window replays from `set_state(qpos, qvel)`;
  reward luck, end-state luck (cubes / effector) and, from the sidecar,
  DIRECTIONAL luck — distance(replayed end, the policy's target at the
  window's end) − distance(recorded end, that target) — for the effector
  and the one cube being moved; all windows and cube-moving windows;
  doubles as S1 at sigma 0.
- `evaluate_final.py` — the standalone final evaluation: 200 seeded
  episodes per run, `full_chunk` or `every_step`, per-episode JSON.
- `analyze_noise_test.py` — advantages per level with paired bootstrap
  intervals and the verdict lines.
- `launch_noise_pilot.sh`, `launch_noise_test.sh` — Part 6. The test
  launcher additionally verifies the recollected sigma-0 dataset against
  the official cube-double files (fields, dtypes, shapes, episode
  boundaries, relabelled reward value sets and statistics) and stops
  before any training if they differ, and runs 5 seeds when the fast
  engine passes its check, 3 on the old engine (the printed analysis
  command carries the right --seeds).
- `tests/test_noise_test.py` — N1–N4, D1, S1, L1, E1, A1, the checkpoint
  round-trip.

Changed (two lines each):
- `configs.yaml` — new keys: `noise.execution_sigma` 0.0,
  `noise.seed_offset` 20261, `general.dataset_path` '' (the empty default keeps
  the download cache; a null default made the flag parser infer NoneType
  and reject any string from the command line -- found on the pod,
  fixed, with a test that parses the flag through both engines'
  load_config),
  `eval.execution` full_chunk (+ `eval.final_episodes`,
  `eval.reset_seed_base`, `eval.checkpoint`, `eval.out_path` for
  `evaluate_final.py`), `general.offline_save_every` 0,
  `general.upload_checkpoints` False. All defaults keep today's
  behaviour (C1).
- `helpers/ogbench_methods.py` — `dataset_folder` parameter: a folder
  serves the dataset files instead of the download cache, raising a
  `FileNotFoundError` that names the missing file.
- `sac_chunked/experiment.py` — `build_env` wraps the one environment
  (training and evaluation share it) and honours `dataset_path`;
  `run_eval` passes `eval.execution`; offline periodic saves and the
  wandb artifact upload behind the two new keys.
- `fast/envs.py` — each worker builds its environment with the wrapper,
  a dedicated noise seed and `dataset_path`.
- `fast/experiment.py` — training pool seeded per agent seed, evaluation
  pool with agent-independent noise seeds (pairs runs); offline periodic
  saves and per-seed artifact upload behind the new keys.
- `sac_chunked/evaluation_chunk.py` — `execution` and `reset_seeds`
  parameters, per-episode successes and returns in the result.
- `sac_chunked/sac_chunk_agent.py` — checkpoint save/load through the
  uncompiled modules with the legacy-prefix strip (bug 1 below).
- `tests/fast/test_collection.py`, `tests/fast/check_v1_evaluation.py` —
  the two `EnvironmentWorkers` call sites carry the new arguments.

## 2. Pilot table and the choices Daniel made

50,000 transitions per level, cube-double-play, this container's CPU.
Luck: 2,000 five-step windows × 16 replays, default singletask task;
directional luck from the targets sidecar. Cube-moving windows shown
(about half of all windows; the all-windows rows are in each level's
`luck.json`).

| sigma | reward luck (mean / p99) | end-state cubes p50/p90 [mm] | directional effector mean/p50/p90 [mm] | directional moving cube mean/p50/p90 [mm] | completion | s per 100k |
|------|-------------|---------------|---------------------|---------------------|-----------|------|
| 0.00 | -0.0010 / 0 | 0.1 / 0.2 | -0.12 / -0.13 / +0.03 | -0.02 / -0.01 / +0.19 | 0.970 | 317 |
| 0.05 | -0.0004 / 0 | 2.3 / 3.4 | +0.12 / +0.19 / +2.41 | +0.03 / +0.07 / +2.51 | 0.972 | 337 |
| 0.10 | -0.0013 / 0 | 4.6 / 6.5 | +0.89 / +1.07 / +5.11 | +0.44 / +0.23 / +5.58 | 0.940 | 348 |
| 0.20 | -0.0050 / 0 | 8.9 / 13.3 | +2.94 / +3.22 / +11.44 | +1.42 / +1.18 / +11.42 | 0.889 | 361 |
| 0.30 | +0.0003 / 0 | 14.4 / 23.0 | +5.35 / +6.30 / +16.85 | +1.48 / +0.18 / +17.52 | 0.488 | 314 |

This table is generated by a script straight from each level's
`luck.json` and `-collection.json` (the sigma rows above are its verbatim
output). An earlier pilot table sent in chat, before the sidecar
recollection, carried a hand-written end-state p50 column (2.9 / 5.6 /
9.4 / 19.1 mm) that matched no `luck.json`; that column was wrong. The
recollection itself reproduced the first pilot's data exactly (same
seeds; the sidecar draws no random numbers), which is why reward luck,
completion and the p90s agree to every shown digit.

Reward luck over five-step windows is ≈ 0 at every level: rewards only
change when a cube crosses the 4 cm boundary, which rarely happens inside
any given window. DIRECTIONAL luck — replayed-minus-recorded distance to
the scripted policy's own target at the window's end — carries the bias
with its sign: ≈ 0 within the replay floor at sigma 0 (Daniel's gate:
passed) and positive, growing monotonically, at every noise level above
(the sigma 0.20 gate — not about 0 — passed too). The recorded data ends
closer to where the policy was steering than the same actions do open
loop. Completion holds at 0.94 / 0.89 through sigma 0.10 / 0.20 and
collapses to 0.49 at 0.30.

Daniel chose: levels **0, 0.10, 0.20**; task
**cube-double-play-singletask-task5-v0**, fallback task1; S1's replay
floor accepted with the corrected wording (section 3).

Task provenance, both sources (they disagree in detail; an earlier claim
that they matched exactly was wrong):
- The QC paper's per-task summary table (the released full-table image in
  github.com/ColinQiyangLi/qc, the paper's appendix), offline phase,
  FQL → QC-FQL: task1 63/66, task2 36/43, task3 22/38, task4 9/11,
  task5 12/37 — largest offline gap task5 (+25).
- The released plot data (`plot_data/ogbench-individual.pkl`) at the 1M
  offline mark: task1 64→80, task2 43→45, task3 28→35, task4 5→11,
  task5 22→41 — largest offline gap task5 (+19).
Both sources agree task5 has the largest offline chunked-vs-single-step
gap. The fallback is task1 because, per the plot data, it is the only
cube-double task where chunking also helps the best-of-N variant
(BFN 73 → QC 83; on task5 BFN 78 vs QC 77) — and the combined method is
best-of-N. The analysis prints a WARNING recommending a task1 rerun if
the sigma-0 chunk-5 minus chunk-1 gap at the 300k and 500k evaluations
is not positive.

## 3. Check results (largest numerical differences)

- **R1–R3** — revert diff empty; revert commit `a8bf8ee` on top of
  `6cbbe00` (fast-forward); both `--help`s exit 0. The AQC work stays
  reachable via branch `aqc-archive` (= `6cbbe00`) — the environment's
  git proxy refuses tag pushes (HTTP 403 on the tag ref, retried on
  Daniel's request with the same error minutes after a branch push
  succeeded), so the archive ref is a branch and the `aqc-archive` TAG
  must be created from a machine with normal push access (one command:
  `git tag aqc-archive 6cbbe00 && git push origin aqc-archive`).
- **C1** — recipe: 300 offline + 2,000 online steps, eval every 1,000
  with 2 episodes, compile off, wandb disabled, seed 0, both engines,
  run twice before any edit and once after all edits with the new keys
  at defaults. Before-pair: bit-identical per engine (only `wall_time_s`
  differs). After vs before: `eval_log.csv` minus wall time identical,
  `metrics.jsonl` byte-identical, both engines. Largest difference: 0.
- **N1** — 500 random steps, wrapped (sigma 0) vs unwrapped:
  observations bit-identical.
- **N2** — numpy global, torch and environment `np_random` states after
  50 noisy steps equal the noise-off states exactly; the run-level half
  of N2 is the C1 after-comparison above. Same seed → same executed
  actions; different seed → different.
- **N3** — executed ≠ commanded under noise, bounds respected, dataset
  stores commanded; replaying commanded actions noise-free from the
  stored state does NOT reproduce the recorded next states (max
  deviation > 1e-4) except at sigma 0 (< 1e-6).
- **N4** — `build_env` returns the wrapper (old engine trains and
  evaluates on that one environment); a fast-engine worker pool at sigma
  0.5 diverges from sigma 0 under identical commands. The evaluation
  pool construction passes the same sigma (and the noise-on smoke
  exercised it end to end).
- **D1** — micro recollection through `collect_noisy_data.py`: same
  fields and dtypes as the official (cached cube-triple) file, sizes =
  episodes × max_episode_steps split 10:1, one terminal per episode at
  its end, observation/qpos/qvel widths match the environment, and the
  relabelled rewards equal OGBench's rule — (cubes within 4 cm of their
  mocap targets) − num_cubes from the pre-action state — with the mask
  marking full success as absorbing. The official cube-double file is
  unreachable from this container (network policy blocks
  rail.eecs.berkeley.edu; Daniel's repo environment allows it, but a
  running session cannot switch environments), so the byte-level size
  comparison against the official cube-double files runs on the pod.
- **S1** — at sigma 0, end positions replay within a floor:
  cubes p90 0.2 mm, effector p90 0.4 mm over 5 steps; the one flipped
  window below reached 9 mm (a cube mid-contact, where the floor
  amplifies chaotically). Cause, found: the
  environment's controller reads the effector pose as the last physics
  substep left it (one 2 ms substep stale), while `set_state` +
  `mj_forward` makes it fresh; the intermediate substep state is not in
  the dataset format, so it cannot be restored (a full `mjData` copy
  replays exactly — verified — but the dataset only stores qpos/qvel).
  Rewards replay exactly EXCEPT where a cube sits within that floor of
  the 4 cm success boundary, whose placed test can then flip — the
  sigma-0 pilot: 1 of 2,000 windows with nonzero reward luck,
  max |reward luck| 0.98, which is also the likely source of the
  sigma-0 reward-luck mean of −0.0010 in the pilot table. The position
  floor (up to 0.5 mm) sits about 6–13× below the sigma 0.05–0.10
  end-state signal (3.4 / 6.5 mm p90). All of it is reported in every
  sigma-0 `luck.json` as `s1_exact_replay`.
- **L1** — at chunk length 1 the sampled window is the single
  transition (all validity 1) and the critic target equals the
  hand-computed `reward + gamma * mask * V(next)` exactly (torch.equal),
  with the same property checked on the fast replay's pooled outputs.
  Both engines run end to end at chunk length 1 with best-of-16
  selection; nothing needed fixing.
- **E1** — `every_step` selects exactly once per executed step (calls =
  episode length) and only first actions reach the environment; the
  policy's parameters are unchanged by evaluation; `full_chunk` keeps
  the old ceil(length/chunk_len) selection count.
- **A1** — synthetic inputs: a built-in drop (0.30 → 0.05 advantage)
  gives YES with the critic branch, equal advantages give NO, and a
  drop with preserved every-step advantage gives the blind-execution
  branch.
- **Checkpoint round-trip** — compiled agent saves clean keys; loads
  into uncompiled and compiled agents; legacy `_orig_mod.`-prefixed
  checkpoints still load.
- **Syntax** — `py_compile` on every new or changed file; `ruff check`
  clean on every new file; `--help` works on every entry point (the
  absl scripts print full help and exit 1, absl's standard behaviour,
  same as OGBench's own generation script).
- **Smoke** — tiny collections at sigma 0 and 0.2 (and the full pilot
  above, which supersedes the 2,000-transition spec), the luck
  measurement on them, and one 300-step online training run per engine
  at sigma 0.2: all exit 0.

**Pod engine check: why critic loss rejected the fast engine.**
Investigated after the pod run; no change made (Daniel's call), the grid
runs on the old engine.
- No computation difference: both engines reduce the critic loss as
  `(valid * (Q - target)^2).mean()` on pre-update parameters
  (`sac_chunked/sac_chunk_agent.py` `update` vs `fast/agent.py`
  `per_seed_losses`), and both log the INSTANTANEOUS loss of that step's
  own batch on every log step. No logging difference either.
- Training differs only in which random streams draw the batches and the
  target noise -- the fast engine's per-seed generators, a different
  stream from the old engine's by design.
- Critic loss is a heavy-tailed per-batch quantity: at one frozen
  checkpoint, 60 batches of the recollected sigma-0 cube-double data give
  loss min 0.14 / median 0.33 / max 1.02 -- a 7.1x spread from batch
  composition alone (the full 1M dataset is more diverse and wider). CPU
  reruns of the check's recipe show the two engines' loss series
  interleaving (cube-double medians 0.41 old vs 0.37 fast; single logged
  steps still differ by up to 3.4x) while mean Q matches to three digits,
  because mean Q is smooth in the batch where squared error is not.
- The check's interval could not absorb that: the two old-engine runs
  share seed 0 and therefore the same batch sequence, so their spread
  measures only GPU nondeterminism, not batch-sampling noise, and an
  instantaneous heavy-tailed metric falls outside it almost surely. The
  pod's pattern -- old 8.21 / 3.66 / 4.40 vs fast 0.90 / 0.93 / 3.86,
  converging by step 2000 while mean Q agreed within 2% throughout --
  fits batch noise on an improving critic, not divergent training.

## 4. Bugs found in existing code

1. `sac_chunked/sac_chunk_agent.py` (state_dict_all/load_state_dict_all,
   lines ~447–459 before the fix): with `chunk.compile_nets: True` the
   agent compiles whole modules, so checkpoints carried torch.compile's
   `_orig_mod.` key prefix and could not load into an uncompiled agent —
   the same bug Daniel's review found in the AQC agent, present in the
   pre-AQC combined code. Fixed (it blocks this work:
   `evaluate_final.py` must load the pod's compiled-run checkpoints);
   save/load now go through the uncompiled modules and strip the legacy
   prefix.
2. `data_gen_scripts/generate_manipspace.py` (OGBench, not this repo):
   defines `--seed` but never uses it — the official generation is
   unseeded and unreproducible. `collect_noisy_data.py` seeds numpy, the
   action space and the first reset from `--seed` (difference listed
   below).
3. OGBench relabelling convention, worth knowing rather than a bug:
   `relabel_dataset` computes `rewards[t]` from `qpos[t]`, the state
   BEFORE action t, while a live `env.step` returns the reward of the
   state after it. `measure_luck.py` applies the dataset's convention on
   both sides.
4. The old engine's offline phase never saved periodic checkpoints
   (`save_every` only fires in the online loop), so an offline-only run
   left no intermediate checkpoints. New key `general.offline_save_every`
   (default 0 = old behaviour).

## 5. Decisions made alone (one line each)

- The `aqc-archive` ref is a branch, not a tag: the git proxy refuses
  tag pushes; the content is identical.
- Per-environment noise seeds: old engine `seed + seed_offset`; fast
  training worker i `seeds[i] + seed_offset`; fast evaluation worker j
  `seed_offset + 1000003 + j` (agent-independent, so evaluation noise
  streams pair across runs); `evaluate_final.py` seeds its wrapper from
  `eval.reset_seed_base` for the same reason.
- `general.dataset_path` is a folder holding standard file names (one
  subfolder per noise level), so OGBench's own loading and relabelling
  path is reused unchanged.
- `collect_noisy_data.py` differences from the official script, besides
  the wrapper: explicit seeding (above), plain progress prints instead
  of tqdm, cube-only branches (the scene/puzzle oracles and the scene
  health-check retry loop don't apply to cube tasks), a completion-rate
  counter read from `info['success']` each time the oracle finishes a
  plan, and a `-collection.json` summary next to the dataset.
- The luck measurement samples windows whose end state is still
  in-episode (no terminal in the window), losing 5 starts per 1,000-step
  episode.
- The sidecar reads the oracle's plan waypoint through the same index
  arithmetic as `PlanOracle.select_action` (its `_plan`/`_t_init`
  attributes — private, but the only unmodified way to see the target).
- Directional luck for the cube uses the oracle's target block and only
  windows where that block stays the same through the window; the
  sidecar is aligned to the loaded dataset by the same episode-end mask
  `load_dataset` applies.
- Reward luck percentiles are over signed values; "a cube moves" means
  any cube travels > 5 mm between the window's start and end states.
- `evaluate_final.py` rebuilds the old-engine agent uncompiled for both
  engines' checkpoints (the fast engine saves the old format) and never
  loads the dataset (`seed_from_offline` off internally).
- Final-evaluation outputs are written into
  `noise{level}_chunk{len}_seed{seed}` folders by the launch script, so
  `analyze_noise_test.py` reads one layout from either engine.
- Fast-engine wandb run names come out `noise0.10_chunk5_s1` (the
  engine's own seed suffix) rather than `_seed1`; the old engine uses
  `_seed1` exactly.
- The engine check falls back to a 2% relative tolerance only if the two
  old-engine runs are bit-identical (a zero-width spread can never
  contain the fast engine), and says so when it happens.
- Bootstrap pairing: seed indices are resampled once per draw and reused
  across arms and levels; episode indices are resampled per level and
  reused across arms (episodes only pair within a level).
- The offline periodic save reuses the 'latest' tag; wandb artifact
  versions keep the history (one artifact per run, one version per
  upload).
- The pilot/grid training seeds are 1, 2, 3.
- Checks against the earlier mistakes list: the wrapper owns its
  generator and N2 proves the streams untouched (shared-generator
  mistake); E1 proves evaluation writes nothing to training state; the
  luck windows and the replay's `pool_chunk_np` masks handle episode
  boundaries (window mistake); every new key lives in `configs.yaml`
  with plain attribute access, so a missing key raises naming it
  (fallback mistake); final evaluations share reset seeds per level and
  the analysis resamples them paired (unpaired-comparison mistake).

## 6. Commands for Daniel

Pilot (already run on this container; rerun on the pod if wanted):

```
bash launch_noise_pilot.sh
```

Reads: one row per level — reward luck and end-state luck (how much the
scripted policy's reactions flattered the data; end-state is the signal
on this task), the scripted policy's completion rate (how usable the
data still is), and collection seconds per 100k transitions. Pick 0 plus
the two highest levels with high completion and clear end-state luck.

Main test (duration: the engine check prints seconds per 10,000 steps
per engine at launch; on this CPU the old engine does 10,000 offline
steps in about 120 s, so expect the printed GPU figure x 100 per
1M-step run, plus about 65 minutes of collection per level):

```
bash launch_noise_test.sh 0.10 0.20
```

Collects the three full datasets (skipping existing ones), runs the
engine check (prints seconds per 10,000 steps per engine and which
engine runs the grid and why), launches the 18 offline runs under nohup
(wandb project `noise-test`), and chains each run's 200-episode final
evaluations (both execution modes for chunk length 5). Everything lands
in `/workspace/noise_runs/`.

When every run has finished:

```
python analyze_noise_test.py --runs_root=/workspace/noise_runs \
  --luck_root=/workspace/noise_data --noise_levels=0.00,0.10,0.20
```

Reads: the table gives success rates and the two advantages with 95%
intervals per level. Line 1 must be YES or the task cannot show a drop
and the result is inconclusive. Line 2 YES means chunking loses ground
under noise — the paper's bias matters in practice. Line 3 says whether
the loss is in the critic (a world-model correction would target it) or
in blind execution. Line 4 is context.

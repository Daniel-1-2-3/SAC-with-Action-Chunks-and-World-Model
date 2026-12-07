# AQC + world-model reconsideration — report

## 0. Summary

Branch: `aqc-wm` · last code commit: `6cbbe00` (this report is the one
commit after it). After Daniel merged `aqc-wm` and `fast-engine` into
main (`5ab7475`), his review round landed three more commits on this
branch — see section 8.
Every check ran and passed: T1–T7 (plus one regression test), L1–L10,
A1 (bit-identical three times: after the removal, after the loop hook,
after all changes), W1 (bit-identical on CPU). **No GPU exists on this
machine** (a cloud container, 4 CPU cores): the smoke runs of Part 9.6
ran on CPU with torch.compile active, so they validate code paths,
metrics and finiteness, NOT speed; the timings in section 3 are
CPU-labeled and say nothing about the pod. W1's GPU repeat and the
GPU smoke runs remain to be run on the pod.

```
git fetch origin && git checkout aqc-wm && git reset --hard origin/aqc-wm
```

## 1. Files

Deleted (the previous exploration direction, Part 2):
- `arms/tree_explore.py`, `arms/tree_switch.py` — the tree arms.
- `train_tree_explore.py`, `train_tree_switch.py` — their entry points.
- `wm/tree_selector.py`, `wm/visit_memory.py`, `wm/episode_bandit.py` —
  the tree selector and its companions.
- `scripts/check_tree_drift.py`, `tests/test_tree_explore.py` — tooling
  and tests of the deleted arms.
- `launch.sh` — replaced by the two launch scripts below.
- The `tree:` and `switch:` blocks in `configs.yaml`, with their
  comments; one comment line in the kept `tdmpc:` block that referenced
  `arms/tree_explore.py` was trimmed to its surviving half (the Part 2.3
  grep must return nothing).

Restored byte-identical from `3ed6315^` (Part 3):
- `sac_chunked/qc_agent.py` — the validated QC port. Imports unchanged
  against today's `sac_chunked/sac_chunk_agent.py`; no edit was needed.
- `arms/qc_arm.py` — its arm. Also unchanged.
- `chunk.qc_num_samples` and `chunk.qc_target` back in `configs.yaml`
  with their original comments.

New:
- `docs/aqc_wm_design_review.md` — the design review (Part 9.1),
  committed before any implementation code.
- `sac_chunked/aqc_agent.py` — AQC: networks (behaviour flow, long
  critic + target, V^h + target, one partial critic + target and one
  per-scale value per k below h), the losses (eq. 5, 12–15), prefix
  pooling (`prefix_pool`), selection (eq. 10 + 16) and the
  variable-length `AQCStepController`.
- `sac_chunked/aqc_wm_execution.py` — the `WorldModelMonitor`
  (offline-only absolute calibration, both triggers) and the
  `ReconsideringCommitmentController` (planned checkpoints, surprise,
  the continuation candidate).
- `arms/aqc_arm.py` — the AQC arm: domain-table resolution from the
  environment name, the arm's own `agent_update` on h-step windows,
  evaluation controllers, checkpoint saves with wandb artifact upload.
- `arms/aqc_wm_arm.py` — the AQC+WM arm: world model (wm.num_dyn
  heads) and proposer training with their own generators, calibration
  scheduling, `eval_plain/`, model checkpoints carrying the proposer and
  the calibration thresholds.
- `train_aqc.py`, `train_aqc_wm.py` — the entry points (both accept
  `--seed`, `--general.env_name` and every existing override; the
  bracket syntax `--aqc.scales=[5]` is accepted).
- `quick_test_aqc_wm.py` — the paired execution test (Part 7).
- `tests/test_aqc.py`, `tests/test_aqc_wm.py` — T1–T7 and L1–L10.
- `launch_quick.sh`, `launch_pair.sh` — Part 8.
- The `aqc:`, `wm:` and `quick:` blocks and
  `general.upload_checkpoints` in `configs.yaml`.

Changed (minimal, behind hooks the combined arm never reaches):
- `sac_chunked/experiment.py` — four additions: an `agent_update` hook
  at the top of the module-level `agent_update`; the `step_controller`
  branch in the online loop plus the `observe` call; per-evaluation
  controller construction with seeded episode resets and the
  `extra_evaluations` second pass in `run_eval`; the final larger
  evaluation for controller arms. A1 is bit-identical around all of it.
- `sac_chunked/evaluation_chunk.py` — the controller path (begin /
  action / observe, seeded resets); the selector and bare-policy paths
  are byte-wise the same logic, one indentation level deeper.

## 2. Every AQC detail the paper leaves unspecified

All proposed values were put to Daniel in one message; he approved 1–6
and 8–11 as proposed and changed 7. Final values:

1. **N = 32** behaviour samples at act time and inside the long critic's
   target (QC's `actor_num_samples`; the paper pins N = 32 only for
   inference, in an appendix).
2. **Heads averaged** (`chunk.q_agg` 'mean', QC's).
3. **2 heads per partial critic** (Table 4 names the ensemble size only
   for the main critic).
4. **Layer norm** on every critic and value function, none on the
   behaviour policy (QC's architecture).
5. **z-score epsilon 1e-6**, added after the square root as eq. 16
   writes it; population variance.
6. **Replay: QC's protocol** — online transitions into the
   offline-seeded ring, uniform sampling (`chunk.online_frac` 0.0),
   capacity rule from `f8d813e`. The paper says only "mixed
   offline-online batches".
7. **Optimizer: AdamW with weight decay 1e-4 on EVERY parameter**
   (Daniel's ruling). The paper's Table 4 says AdamW with no decay
   value; the authors' group works in JAX, where optax.adamw's default
   decays every parameter, so that is the likeliest reading — and the
   value is passed explicitly because torch's own AdamW default (1e-2)
   would be a silent 100x difference. `aqc.optimizer: adam` remains an
   option, and T1 runs under adam on both sides so it still compares
   exactly against the restored QC port.
8. **Long-critic target: argmax under the ONLINE critic, evaluated on
   the target critic** (QC's code; the paper writes a direct max over
   the target critic, exposed as `aqc.target_argmax: target`).
9. **Ties** in the (scale, candidate) argmax: scale in K's listed
   order, then candidate index (T5 verifies on exact float ties).
10. **Flow-matching loss masked per position by step validity** (the
    paper's eq. 5 writes no mask; boundary-crossing windows need one,
    and the validated port already does this).
11. **No target copies of the per-scale value functions V^k** — nothing
    bootstraps from them (eq. 15 targets the TARGET partial critic;
    selection reads the online V^k; the paper lists EMA targets only for
    the critics and V^h).

Found while implementing (recorded, my calls):
12. Evaluation randomness (Daniel's B1 ruling): the agent, the world
    model and the proposer each keep an evaluation generator re-seeded
    from (seed, step) at every evaluation; on the controller path each
    evaluation episode's reset is seeded from (seed, step, episode), so
    `train_aqc.py` and `train_aqc_wm.py` are evaluated on identical
    start states. The combined arm's evaluation is untouched.
13. The surprise distance is the L2 norm between the predicted and the
    encoded real latent — this project's latent-drift convention.
14. Before the first calibration the thresholds are None and no trigger
    can fire; calibration runs at model update 1 and every
    `wm.calibrate_every` after, so thresholds exist from the start,
    self-consistently for the model of that moment.

## 3. Check results

- **T1** — PASS. One update of AQC's long critic and behaviour policy
  (identical batch, injected identical noise, copied weights, adam on
  both sides) equals the restored `QCAgent`'s update within rtol 1e-5 /
  atol 1e-6 on every parameter of the critic, the behaviour flow and
  the target critic; AQC with K = {h} picks bit-for-bit the same chunk
  as `QCAgent.best_of_n` on shared candidates.
- **T2** — PASS. Prefix reward sums, masks, validity and next
  observations at k = 1, 2, 3, 5 equal a plain-Python loop (64 windows,
  boundary-crossing included; pooled rewards within 1e-5, masks and
  validity exact); at k = h everything equals `sample_chunks`' output
  for the same start indices (masks, validity, observations and actions
  bit-exact; pooled rewards within 1e-5 — the two paths reduce in a
  different order).
- **T3** — PASS. On a hand-written window with nonzero rewards the
  partial target is discount^k with the mask at k into the target V^h
  (checked at k = 2 and 3 against closed-form numbers), and validity at
  k = 3 is 1 while validity at k = 4 is 0 across the termination.
- **T4** — PASS. The expectile fit (kappa 0.9) of 1,000 fixed values
  converges above the sample mean, within 1% of the bisected
  closed-form 0.9-expectile.
- **T5** — PASS. Selection equals a brute-force loop over the formula
  on 5 random candidate sets, and on exact float ties (constant critics
  returning discount^k, no standardization) the winner is the first
  scale in K's order, candidate 0.
- **T6** — PASS. With standardization on, replacing the value functions
  with constants (0, −5, 42) never changes the selection; with it off,
  the constants move the pick. (The cancellation is exact in real
  arithmetic; constants of 1e6 would quantize float32 score differences
  away, which is a float artifact, so moderate constants are used.)
- **T7** — PASS. A scripted selection of k* = 1 then 5 executes exactly
  those actions of the right chunks; an episode ending mid-commitment
  starts the next episode with a fresh decision; scale shares pop as
  0.5 / 0.5.
- **L1–L10** — all PASS, as described in the commit `73d8f65` message;
  the strongest: L1 (1,000 scripted steps bit-identical to plain AQC
  with triggers off, the world model provably untouched), L4 (absolute
  calibration: same-distribution ~1% within 0.5 points, zero error
  exactly 0%, doubled values 100%; the forbidden rank-based variant
  implemented in the test keeps firing ~1% on a near-perfect model,
  proving the test catches the project's old flaw).
- **A1** — PASS, three times. The baseline pair at `385a1e6` was
  bit-identical run to run (eval rows AND every metrics.jsonl line), so
  the noise envelope is zero; the rerun after the removal, the rerun
  after the loop hook, and the rerun after all changes each match the
  baseline bit for bit.
- **W1** — PASS on CPU. `train_aqc.py` vs `train_aqc_wm.py
  --wm.planned_checkpoints=False --wm.surprise=False`, 300 offline +
  1,000 online steps (online updates, two evaluations and the
  eval_plain pass included), seed 0: every AQC network parameter
  bit-identical (largest difference exactly 0). The GPU repeat could
  not run here (no GPU); on the pod, rerun both and report the largest
  difference against the GPU's own run-to-run noise.

### Smoke runs (CPU, code-path validation only — not the brief's GPU runs)

All smoke runs use cube-triple task 5, seed 0, 2,000 offline + 6,000
online steps, eval every 3,000 (2 episodes), 4 final-eval episodes,
`torch.compile` on, 4 CPU threads (this container has no GPU).

1. **`train_aqc.py`** — exit 0 in 1,689 s. Every loss finite and
   logged to the end (`aqc/long_critic_loss` 0.95,
   `aqc/partial_critic_loss_k1` 0.41, `aqc/long_value_loss` 0.29,
   `aqc/partial_value_loss_k1` 0.15, `aqc/behaviour_policy_loss`
   0.28 at step 8,000). Both scales get used online:
   `select/scale_share_k1` ≈ 0.24–0.51 per window,
   `select/scale_share_k5` the rest; `select/realized_commitment_mean`
   ≈ 2.9–3.9. `final_eval/` written. Success stays 0.0 — expected for
   2k offline updates on cube-triple.
2. **`train_aqc_wm.py`** — exit 0 in 2,399 s. All of the above plus
   every `wm/` loss finite (`wm/loss_total`, `loss_consistency`,
   `loss_reward`, `loss_value`, `wm/proposer_loss` 0.024 at the end),
   all `commit/` diagnostics present (`surprise_threshold`,
   `disagreement_threshold_d1..d5`, `reconsider_rate`,
   `realized_commitment_mean`), `eval_plain/success_rate` logged, and
   `commit/surprise_exceed_rate_offline` = 0.0110 ≈ the 0.01 target
   (45/4,096 fresh samples). `commit/reconsider_rate` stayed 0.0 for
   the whole run: online surprise and disagreement never crossed the
   offline 99th-percentile thresholds in this tiny run. That is the
   calibration working as specified, not dead wiring — L3 proves a
   useless model fires on every mid-chunk step and L4 that absolute
   calibration forces no rate; expect nonzero rates on the real runs,
   and watch `commit/reconsider_rate` there. With zero
   reconsiderations the controller degenerates to plain AQC exactly:
   runs 1 and 2 evaluate bit-identically (same mean return, same
   coherence to all printed digits) — W1 and the seeded evaluation
   resets visible in the real loop. (`commit/planned_share`,
   `surprise_share` and `continuation_win_rate` only log on windows
   with at least one reconsideration, so they are absent here by
   design.)
3. **`train_aqc_wm.py --wm.tail=repeat`** — exit 0 in 2,250 s, same
   checks pass.
4. **`train_aqc_wm.py --aqc.scales=[5]`** (single scale) — exit 0 in
   2,107 s. Exactly the single-scale shape: `select/scale_share_k5`
   = 1.0 and no other share key, no partial-critic or per-scale-value
   losses logged, every remaining loss finite, all `commit/`
   diagnostics present, `commit/surprise_exceed_rate_offline` = 0.0100.
5. **Quick test** (fresh 3,000-update offline phase, 4 episodes per
   mode, compile ON, after the checkpoint fix of section 8) — exit 0.
   The offline phase took 36 min; the mode phase needed one operational
   fix: it launches 8 mode workers in parallel, and with the launch
   scripts' `OMP_NUM_THREADS=4` on this 4-core container that meant 32
   threads thrashing 4 cores (a first attempt was killed at a 2-hour
   task cap with one mode finished). Re-run with `OMP_NUM_THREADS=1`
   per worker and `--quick.load_dir` pointed at the already-finished
   offline checkpoint, all 9 modes completed in 187 s with the full
   table and all five verdict lines. Worth knowing for the pod: keep
   per-worker threads low there too, since the workers multiply.
   Every mode scored 0/4 successes, so verdict 1 prints FAIL
   (aqc − qc = +0.000) — expected, not alarming: a 3,000-update CPU
   checkpoint has no task signal, and this run validates the code
   path, not the method. The reconsideration wiring is visibly alive
   in the quick harness: reconsider_rate 0.45 for aqc_wm and
   aqc_wm_planned, 0.47 for repeat_tail, 1.00 for aqc_every_step,
   0.00 for plain aqc, and mean commitment varies by mode as it
   should (5.00 qc, 3.12 aqc, 1.36 every_step).
6. **Quick test with `--quick.load_dir`** pointing at smoke run 2's
   output (2 episodes, compile ON — the loaded checkpoint was written
   BEFORE the checkpoint fix, so this also exercises the legacy
   "_orig_mod." stripping) — exit 0 in 87 s. Every key of run 2's
   compiled nets carries the "_orig_mod." prefix, and all 9 mode
   workers loaded that file and ran their 2 episodes: the legacy strip
   proven on a real pre-fix checkpoint, not only in the unit test.
   Verdict 1 correctly reports "skipped (the loaded checkpoint is not
   offline-only)". Reconsider rates are 0.00 for the wm modes here,
   matching run 2's own online phase (the calibrated 99th-percentile
   thresholds never fire at this scale), and 1.00 for aqc_every_step
   as forced.

**Final A1** — after everything (the AQC work, the merge of main, and
section 8's fixes), `train_combined.py` with the A1 recipe matches the
`385a1e6` baseline bit for bit: eval rows and every metrics.jsonl line.

CPU throughput, from checkpoint mtimes and the eval log's
`wall_time_s` (gradient updates dominate; 4 threads): `train_aqc`
≈ 0.54 s per update — ≈ 90 min per 10k offline updates and ≈ 31 min
per 10k online env steps (one evaluation included); `train_aqc_wm`
≈ 0.77 s per update — ≈ 128 min per 10k offline, ≈ 43 min per 10k
online. The repository's own banner estimates GPU ≈ 50× this.

## 4. The limitations table (Part 6)

| AQC limitation (Appendix A) | What this work does |
|---|---|
| Chunk sizes K are fixed and hand-chosen | Realized commitment lengths can end at any step from 1 to h: a planned checkpoint or a surprise ends a commitment early, and `commit/realized_commitment_mean` plus the wandb histogram show what is actually executed. The critics still only score scales in K. |
| Chunks run open-loop; closed-loop execution left to future work | The main target. Commitments are reconsidered from real observations when the world model flags them, and AQC's own critics decide what happens: the model supplies timing only, never values. |
| Critic training cost grows with the number of scales | Tested, not claimed: the quick test's `qc_wm` mode (K = {h} plus both triggers) against `aqc`, and `train_aqc_wm.py --aqc.scales=[5]` for a real run (smoke run 4 exercised it end to end). If the single-scale variant matches full AQC, the extra critics can be dropped. |
| Depends on the behaviour policy's diversity; standardizing is fragile with small N or a shifting policy | Not addressed. The continuation adds one candidate to 32; candidate generation and z-scoring are AQC's, with those fragilities intact. |

## 5. Bugs found in existing code (named, not fixed)

1. `sac_chunked/experiment.py:341` vs `sac_chunked/evaluation_chunk.py`
   step call: the online loop rescales actions through
   `ENV_ACTION_LOW/HIGH` before `env.step`, evaluation does not. Today
   the bounds are −1/1 so the rescale is the identity and nothing is
   wrong, but any change to those constants would silently make
   training and evaluation act differently.
2. `.gitmodules` declares the submodule `baselines/qc`, but no gitlink
   entry was ever committed (the tree at `385a1e6` has none), so
   `git submodule update --init baselines/qc` fails with "pathspec did
   not match". The QC reference had to be cloned separately.
3. `wm/chunk_proposer.py train_step` calls `policy.noise(batch)` — a
   one-argument signature only `ChunkAgent` satisfies; any policy with
   generator-explicit noise cannot be passed directly (the new arm
   wraps AQC in a facade rather than editing the kept file).

## 6. Decisions made on my own (one line each)

- The bracket syntax `--aqc.scales=[5]` is normalized to the bare comma
  list before parsing (elements rejects the brackets).
- `chunk.chunk_len` is forced to the resolved horizon h by the entry
  points, before the loop builds the replay.
- `select/scale_share_k*` counts normal decisions and fresh-candidate
  wins at reconsiderations; a continuation win is not a scale pick (it
  is counted in `commit/continuation_win_rate`).
- After a continuation win, a planned checkpoint is recomputed over the
  extension from the current real state ("triggers stay active").
- `eval_plain/` fires on the first evaluation and then whenever
  `wm.eval_plain_every` steps have passed since the last plain pass
  (evaluation steps need not be multiples of the interval).
- The evaluation-seed formulas are spelled out in the code:
  generator (seed·1000003 + step) mod 2^63; episode resets
  ((seed·1000003 + step) mod 2^31) + episode.
- The world model's generators are seeded seed + 20177 (numpy) and
  seed + 30211 (torch), auditable constants.
- Checkpoints save as `aqc_<tag>.pt` and `model_<tag>.pt`; the model
  file carries the proposer and the calibration thresholds, so
  `--quick.load_dir` restores everything evaluation needs.
- The quick test's `qc` and `qc_wm` modes restrict the LOADED agent to
  scales = {h} (T1 shows that equals QC's act rule) instead of building
  a separate QC agent.
- A `--quick.load_dir` checkpoint from `train_aqc.py` (no world model)
  runs only the `qc` and `aqc` modes, with a printed notice.
- The quick test's per-episode re-seeding: sampling generator
  `manual_seed(episode)`, tail generator `manual_seed(episode +
  1000003)`, per the brief's "(episode e)".
- The final larger evaluation runs for controller arms only, so the
  combined arm's behaviour (A1) is untouched.
- Smoke runs executed on CPU here (no GPU), and the quick-test smoke
  used cube-triple task 4: the cube-double dataset is not on this
  machine and this container's network cannot reach
  rail.eecs.berkeley.edu (launch_quick.sh downloads it on the pod).
- The one remaining ruff finding class in new files (broad
  `except Exception` around torch.compile and wandb uploads) matches
  the repository's existing fallback idiom.

## 7. Exact commands, in order

1. `bash launch_quick.sh` — sets up the pod, downloads cube-double,
   launches the quick test under nohup into `quick_aqc_wm.log`.
   Expected duration: roughly 3–5 hours on the pod's GPU (from the
   smoke timings: phase 1 is 500k offline updates with the world model,
   measured at 0.77 s/update on 4 CPU threads; at the banner's ≈ 50×
   GPU speedup that is ≈ 2–3 h, and phase 2's 9 modes × 200 episodes
   run in parallel workers, adding well under an hour on top).
2. Read the verdict lines at the end of `quick_aqc_wm.log` (also in
   `quick_results.md`): line 1 must PASS before anything else — if it
   fails, the AQC implementation may be wrong and the long runs should
   not start. Line 2 says whether the method helps AND beats the
   random-timing control; line 3 isolates timing (and flags when
   every-step reconsideration matches, meaning the model only saves
   compute); line 4 isolates the proposer tail; line 5 says whether a
   single critic with the world model matches full AQC (limitation 3).
3. `bash launch_pair.sh` — only if the implementation check passed.
   Launches `t5_aqc_s0` and `t5_aqc_wm_s0` on cube-triple task 5
   concurrently (wandb project aqc-wm, checkpoints every 100k steps,
   uploaded as wandb artifacts).
4. To rerun the quick test's evaluation modes on a checkpoint from the
   long runs:
   `OMP_NUM_THREADS=2 python quick_test_aqc_wm.py
   --quick.load_dir=/workspace/runs/t5_aqc_wm_s0 --quick.episodes=200
   --general.out_dir=/workspace/quick_from_t5` — the task is read from
   the checkpoint directory, and the implementation-check line is
   skipped unless the checkpoint is offline-only.

## 8. Daniel's review round after the merge to main

Daniel merged `fast-engine` (PR #2) and `aqc-wm` (PR #3, at `9981995`,
before this report) into main as `5ab7475`, reviewed, and sent three
items. `aqc-wm` merged main back (fast-forward) and carries the fixes:

1. `232283c` — **checkpoint fix (blocking)**. torch.compile wraps
   `actor_bc_flow`, `long_critic` and `long_critic_target`, so
   `state_dict_all` saved keys under `_orig_mod.` and the quick test's
   mode workers, which rebuild the agent, crashed on `load_state_dict`.
   Checkpoints now read and write the wrapped module
   (`uncompiled_module`, the idiom `wm/chunk_proposer.py` already used
   with `_raw_net`), and loading strips a leading `_orig_mod.` so
   checkpoints saved before the fix still load — smoke run 6 above
   loads such a checkpoint. Two new tests round-trip
   compiled↔uncompiled and a legacy-prefixed checkpoint (10 tests in
   `tests/test_aqc.py` now).
2. `12a15b1` — **calibration schedule**. `_model_updates %
   calibrate_every == 1` never fires for `calibrate_every = 1`;
   `(_model_updates - 1) % calibrate_every == 0` keeps the documented
   schedule (updates 1, 1 + calibrate_every, …) for every value. For
   the default 1000 the schedule is unchanged, so the smoke runs above
   remain valid.
3. `6cbbe00` — **retired fast-engine tree arms removed**.
   `fast_tree_explore.py` / `fast_tree_switch.py` import
   `wm/episode_bandit.py` and read the `tree:` config block, both
   deleted with the tree direction, so they broke the moment the two
   branches met. Deleted: both entry points, the two tree arm classes
   and the tree-only `fast_model_report` in `fast/arms.py`, the
   tree-only parts of `fast/tree.py` (`FastProposer`, `FastModelStep`,
   `FastVisitMemory`, `FastTreeSelector`, `FastTreeSwitchSelector`) and
   `tests/fast/test_tree.py`. `FastWorldModel` and its stacked-forward
   helpers stay in `fast/tree.py`: `tests/fast/test_agent.py`'s S2
   world-model checks use them. Nothing else in the repository
   references the deleted names (`FAST_ENGINE_REPORT.md` mentions the
   tree arms as the historical record of that brief and was left
   alone). `fast_combined.py` verified end to end afterwards; all 35
   remaining tests pass.

After the fixes, the final A1 run and smoke runs 5–6 above were
executed on the fixed code. Daniel asked for runs 5–6 "on the GPU";
this machine has none, so they ran on CPU with compile ON and are
labeled accordingly — the GPU repeats remain for the pod, as with
every other GPU item in this report.

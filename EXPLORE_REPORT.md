# The recovered explore arm (`explore_v1`)

Everything below is **read in code** from git history; nothing in this
file was executed. Line numbers refer to the files at commit `8722bfc`.

## 1. The commit the Sep 15 run used

`git log --all -- train_wm_explore.py` returns exactly two commits:
`8722bfc` ("explore clean", 2026-09-15, creates the arm) and `caa9bb6`
("Remove the old exploration method (PyTorch and JAX)", 2026-11-26,
deletes it). Between them, `git diff 8722bfc 3ed6315 --
wm/chunk_selector.py tdmpc/agent.py` is empty — the bonus code never
changed after its creation; only `configs.yaml` training keys moved
(`f8d813e`, `3ed6315`, both 2026-09-16, AFTER the run) and `085818a`
(2026-11-26) refactored the selector just before the removal. So the
only version of the PyTorch bonus that ever existed is the one at
`8722bfc`, committed 2026-09-15 20:53 — the same day as the run.
`b9981bf` (2026-09-17) only ADDS a JAX port (`combined_jax --use_wm`);
the PyTorch arm is unchanged there. Note the run therefore also PREDATES
`f8d813e` ("Match four training details exactly to the reference qc
repo"), so today's SQC training differs from the run's training in those
four details; the kill test uses today's SQC training for all arms, as
the brief specifies. `repo_explore.zip` is not in the repository or its
history.

**Caveat (assumed, needs Daniel):** `COMMANDS.txt` at `8722bfc` (line
33) launches the seed-2 task-4 explore run as `t4_wm_explore_s2`, with
NO `wm_explore.*` or `tdmpc.*` overrides — the brief calls the run
`t4_explore_s2`. If that is the same run under a shortened name, it ran
on the `configs.yaml` defaults quoted below. Please export the run's
wandb config (`api.run(...).config`) so every key below can be checked;
until then "the run used the defaults" is assumed, not verified.

## 2. The bonus, as the code computes it

Selection happens in `wm/chunk_selector.py` `select()` (line 243) and
`_select_uncertainty_scaled()` (line 299). With `bonus_beta > 0`, not
eval mode, and a model present (line 341):

- Candidates (line 253–259): 16 chunks from the one-step actor,
  `cands = self.policy.sample_chunk(feat_n)` — internal noise from the
  global torch stream. Critic values (line 261–263):
  `qs = self.policy.critic(feat_n, cands)`;
  `critic_score = self.policy._agg(qs).squeeze(-1)`.
- Disagreement and novelty (lines 345–347):
  `d = self._candidate_disagreement(feat_n, cands)`;
  `ratio = d / max(self.model.data_disagreement, 1e-10)`;
  `nu = torch.clamp(ratio - 1.0, 0.0, self.nu_cap)` with `nu_cap` 1.0.
- Scale (lines 348–357), `bonus_scale='spread'` (the config default):
  `sigma_q = critic_score.std(correction=0)` — population std of the 16
  candidates' critic values at this state;
  `s_rel = clamp(s_unc / mean, 0, 1)` if `use_rel_unc` else `ones` —
  and the config default is `use_rel_unc: False`, so the factor is 1;
  `scale = self.bonus_beta * g * sigma_q * s_rel`.
- `bonus = scale * nu`; `score = critic_score + bonus`; argmax of
  `score` is executed (lines 358–361).

So with the run's defaults the executed-candidate score is exactly

    score_i = Q_i + beta * g * sigma_Q * nu_i          (beta = 1.0)

which matches the notes' `beta_active * g * sigma_Q * rel_unc_i * nu_i`
once two namings are unified: the code has no separate `beta_active`
— `g` IS the per-episode bandit output in {0, 1} (the `gate` property,
lines 212–213: `if self.controller == 'bandit': return
float(self.bandit_arm)`), so `beta_active = beta * g`; and `rel_unc_i`
is 1 because `use_rel_unc` defaults to off (notes agree).

- Bandit (lines 162–208): per episode, sliding window of the last
  `bandit_window` = 40 finished (arm, real episode return) pairs
  (config line 242; the constructor default 20 is overridden), UCB
  `means[k] / range + bandit_c * sqrt(2 ln n / counts[k])` with
  `bandit_c` 1.0 — note the window-range normalization of the mean,
  which the brief's notes do not mention. Hooks: `begin_episode` picks
  the arm, `report_episode_return` records the return
  (`sac_chunked/experiment.py` calls both, online episodes only).
  `progress_gate: True` sits in the config but is dead under
  `controller: bandit` (the `gate` property returns the bandit arm
  before the progress logic is reached).
- Evaluation: `select(eval_mode=True)` never enters the bonus branch
  (line 341 tests `not eval_mode`), so eval is the plain critic argmax.

## 3. d_i, d_ref and the world model

- `d_i` (`wm/chunk_selector.py` lines 429–434): `path_disagreement` of
  the candidate's 5 actions from the encoded real state.
  `tdmpc/agent.py` lines 251–266: the actions roll through the dynamics
  ENSEMBLE's mean latent; each step's per-dimension variance across the
  `num_dyn` = 4 heads (config line 237) is reduced by
  `reduce_disagreement` (lines 226–233; `novelty: model` → plain
  `var.mean(-1)`); `novelty_at: path` → mean over the 5 steps.
- `d_ref` = `self.model.data_disagreement`, updated INSIDE every model
  update (`tdmpc/agent.py` line 382) by `update_novelty_reference`
  (lines 416–442). With the config default `tdmpc.ref_mode: rollout`
  (configs.yaml line 169): `path_disagreement` over the first
  `chunk_len` REAL replay actions of every window that stays inside one
  episode, starting from the window's encoded real start latent
  (zs[:, 0] of the same forward pass the losses used), then
  `data_disagreement = 0.99 * old + 0.01 * new` (lines 440–441).
- World model: the TD-MPC2 latent model in `tdmpc/`, trained during
  offline AND online phases (`arms/wm_explore.py` `model_update`, lines
  90–100, called by the loop every `tdmpc.train_every` steps in both
  phases), on windows sampled with `tdmpc.online_frac` — config default
  **0.5** (configs.yaml line 159).

## 4. Differences from the brief's notes (none fixed here)

1. **Both "Sep 3 fixes" that Part 5 assigns to `explore_v2` are already
   the defaults at `8722bfc`, and the run command passes no overrides:**
   - `tdmpc.ref_mode: rollout` (configs.yaml line 169) is exactly the
     matched novelty reference: `d_ref` is measured by the SAME
     `path_disagreement` (5-step imagined rollout from a real start
     latent, real replay actions) as `d_i` — the arm's own docstring
     calls it "the v5 fix A, built Sep 3". It differs from the v2 spec
     only in parametrization: the EMA coefficient is hardcoded
     0.99/0.01 (no `ref_tau` key), it refreshes at EVERY model update
     (no `ref_every` key), and the latents come from the update's own
     loss forward pass rather than an explicit eval-mode recompute.
   - `tdmpc.online_frac: 0.5` (configs.yaml line 159) is the second fix
     verbatim, already on by default; the critic and actor sampling are
     untouched (`chunk.online_frac` stays 0.0, line 85).
   **Question for Daniel (Part 5 requires it): what should `explore_v2`
   be instead?**
2. The bandit's UCB normalizes the window means by the window's return
   range (`means[k] / rng_`, line 196) — absent from the notes.
3. `use_rel_unc` is off by default, so the run's bonus had no relative-
   uncertainty factor (the notes anticipated this).
4. The run name in `COMMANDS.txt` is `t4_wm_explore_s2`, not
   `t4_explore_s2` (section 1 caveat).
5. Nothing else deviates from the notes: `sigma_Q`, `nu`, `nu_cap`,
   the per-episode bandit over {0, beta}, and the model's training
   schedule are as the notes expect.

# JAX port report

Reference: the PyTorch code on branch `jax-engine` (unchanged from
`wm-explore` at the time of writing). The PyTorch code stays the reference
and must not change behaviour; all new code goes in `jax_engine/` and new
entry points. Line numbers below are against this branch's files.

## Part A: inventory of components to port

Each entry names the PyTorch reference (file:lines) the JAX side must
match. "Match" is defined by the equivalence checks E1-E10 in the brief,
with weights converted from a PyTorch export.

### 1. Networks - QC-FQL side (`sac_chunked/sac_chunk_agent.py`)

| component | reference | notes for the port |
|---|---|---|
| custom Linear init `_reference_init` | sac_chunk_agent.py:20-28 | Xavier-uniform weights + zero bias on EVERY Dense layer, output layers included (it already mirrors flax `default_init`; the JAX side uses variance_scaling(1.0,'fan_avg','uniform') and must NOT fall back to flax Dense's LeCun-normal default) |
| MLP builder `build_mlp` | sac_chunk_agent.py:30-43 | Dense -> GELU -> LayerNorm per hidden layer, no output activation; LayerNorm eps must match torch's 1e-5, not flax's 1e-6 |
| `ActorVectorField` | sac_chunk_agent.py:44-60 | one class, two uses: flow BC velocity field (with_time=True) and one-step actor (with_time=False) |
| `ChunkCritic` ensemble | sac_chunk_agent.py:62-74 | ensemble of independent critic MLPs over (feat, flat chunk) |
| `ChunkAgent` construction | sac_chunk_agent.py:76-146 | parameter grouping, the three Adam optimizers (record lr/betas/eps per optimizer in Part B), target-critic copy |

### 2. Networks - TD-MPC2 world model (`tdmpc/model.py`)

| component | reference | notes for the port |
|---|---|---|
| `symlog`/`symexp` | model.py:37-44 | |
| `two_hot` / `from_two_hot` / `soft_ce` | model.py:45-78 | bin count, vmin/vmax, symlog-spaced grid |
| TD-MPC2 weight init | model.py:93-104, 180-195, 274 | trunc_normal std 0.02 (with torch's +/-2 std truncation), zeroed last layers of value heads and reward head |
| `SimNorm` | model.py:105-121 | softmax over dim-8 simplices |
| `NormedLinear` | model.py:123-153 | LayerNorm + Mish; exact Mish definition and LayerNorm eps go in Part B |
| `mlp` builder | model.py:140-153 | |
| `EnsembleMLP` | model.py:155-220 | heads evaluated in one batched call; `zero_output` model.py:192-194 |
| `TDMPC2Nets` | model.py:222-393 | encoder :294-296; dynamics ensemble `next_all`/`next` :297-306 (num_dyn=4; mean of heads stays on the SimNorm simplices); reward head :308-313; policy prior `pi` :315-336 (squashing, log-std bounds); Q heads + targets `q_logits`/`q_values`/`q_subset` :337-393 (min vs mean differs BY CALL SITE - record each call site's rule in Part B) |

### 3. Losses and single update steps

QC-FQL side:

| component | reference | notes |
|---|---|---|
| chunk TD target | sac_chunk_agent.py:193-199 + experiment.py:128-134 | n-step discount per chunk, target critic aggregation |
| critic update | sac_chunk_agent.py:283-356 | ensemble loss, weighting, grad flow |
| flow BC loss | sac_chunk_agent.py:357-372 | time sampling, interpolation, noise distribution |
| flow action generation | sac_chunk_agent.py:167-180 | Euler integration, `flow_steps` 10, time grid |
| actor update | sac_chunk_agent.py:373-448 | one-step distillation + Q term, BC weight alpha 300 |
| joint update order | sac_chunk_agent.py:221-282 | what updates before what, which tensors detach |
| target update | sac_chunk_agent.py:458-462 | tau, which parameters |
| `agent_update` orchestration | experiment.py:155-186 | replay sampling rule for critic/actor batches, bc batch |

TD-MPC2 side (`tdmpc/agent.py`):

| component | reference | notes |
|---|---|---|
| `RunningScale` | agent.py:20-46 | percentile scale for the prior loss |
| optimizer construction | agent.py:110-124 | encoder at lr*enc_lr_scale, prior has its OWN Adam with eps 1e-5 |
| `_td_target` | agent.py:272-284 | min over two random target Q heads at a sampled prior action |
| `update` | agent.py:285-356 | order: losses -> novelty hook (:322-323) -> backward -> clip_grad_norm (:326-328) -> step -> prior update -> target soft-update |
| `_losses` | agent.py:452-493 | rho-discounted consistency/reward/value on one latent rollout; rollout through the ensemble mean |
| `_chunk_value_loss` | agent.py:494-532 | chunk q_mode value loss on the QC critic's chunk batch |
| prior losses + update | agent.py:533-622 | `_pi_loss` :533-541, `_pi_loss_chunk` :542-566, `_update_pi` :567-622 |
| target soft update | agent.py:623-626 | |
| novelty reference machinery (explore arm only) | agent.py:357-451 | `reward_weights` :357-382, `reduce_disagreement` :383-392, `path_disagreement` :393-423, `update_novelty_reference` :424-451 (EMA 0.99/0.01, ref_mode 'rollout', guarded by `track_novelty_reference`) |

### 4. Candidate generation, best-of-16, explore bonus, bandit

| component | reference | notes |
|---|---|---|
| candidate noise + chunk sampling | sac_chunk_agent.py:153-166 | `noise` (standard normal, chunk_dim), `sample_chunk` (clamp +/-1) |
| `act` | sac_chunk_agent.py:181-192 | |
| selector construction | wm/chunk_selector.py:36-115 | all explore knobs |
| `score_candidates` | wm/chunk_selector.py:242-260 | best-of-16 critic scoring |
| `select` | wm/chunk_selector.py:261-307 | bonus only when collecting; eval_mode is always pure argmax |
| `_select_uncertainty_scaled` | wm/chunk_selector.py:308-438 | sigma_Q = population std of the 16 critic values; nu = clamp(d/d_ref - 1, 0, nu_cap) |
| `_candidate_disagreement` | wm/chunk_selector.py:439-444 | calls `path_disagreement` |
| episode bandit | wm/chunk_selector.py:116-241 | `report_episode_return` :120-148, `begin_episode` :153-210 (sliding-window UCB, window 40, c 1.0, means normalized by the window's return range), `gate` :211-215, `report_episode_discounted` :216-234, `pop_stats` :235-241 |
| model rollouts used in selection | tdmpc/agent.py:159-271 | `encode` :159-164, `rollout_chunk` :165-193, `imagine_chunk` :194-207, `rollout_pi_chunk` :208-227, `terminal_value` :228-242, `chunk_q` :259-271 |

### 5. Replay

| component | reference | notes |
|---|---|---|
| buffer layout | sac_chunked/replay.py:20-66 | slot-major flat chunk layout: `action[window].reshape(B, h*action_dim)` |
| `add` | replay.py:70-89 | |
| `seed_from_offline` | replay.py:90-126 | offline dataset ingest; the JAX engine stores the 3M-transition dataset ONCE on the GPU, shared by all seeds; only online buffers are per seed |
| `_starts` (offline/online mixing) | replay.py:127-148 | critic/actor use this reference rule; the world model's windows use `tdmpc.online_frac` 0.5 |
| `sample_chunks` | replay.py:149-173 | chunk flattening order, per-chunk discount/mask |
| `_windows` / `sample_model_windows` | replay.py:174-201 | |
| dataset loader + sha256 gate | experiment.py:54-74 (loader today) | to be written for the JAX engine: print path + sha256, refuse a mismatch. Official hashes from Daniel (downloaded fresh from OGBench on the pod): `cube-triple-play-v0.npz` = `4e09a9f5ba7eaba59350dbef7e85887b9a2746490c69eaa83af34a3f9029202b`, `cube-triple-play-v0-val.npz` = `bd6cb3817fc464d7afc50bd90d766f353bc5b8d097579c70afe680a9aa0404a6` |

### 6. Training loop, evaluation, checkpointing

| component | reference | notes |
|---|---|---|
| config loading | experiment.py:35-47 | shared config keys keep names and meanings |
| `build_env` + noise wrapper | experiment.py:54-74, helpers/execution_noise.py:1-36 | sigma 0 pass-through; env seeding must match exactly; one CPU subprocess env per seed in the JAX engine |
| `Arm` base + save | experiment.py:75-154 | build order (model before selector) |
| `run` | experiment.py:187-445 | offline loop :308-330 (model update every `train_every`, metrics every `log_every`), online loop :331-445, `run_eval` :262-293 (bonus always off), `upload_checkpoints` :294-306 (wandb artifact + verified upload), `begin_episode` :344- |
| eval loop | sac_chunked/evaluation_chunk.py:12-105 | chunk open-loop execution, success rule |
| eval CSV | evaluation_chunk.py:106-129 | |
| checkpoint contents | sac_chunk_agent.py:463-478, tdmpc/agent.py:632-638 | JAX checkpoints must hold: all parameters, all optimizer states, RNG keys, bandit state, novelty EMA |
| arms + entry points | arms/combined.py:16-25, arms/wm_explore.py:48-110, train_combined.py, train_wm_explore.py | JAX engine gets its own entry points; `control` = beta 0 |

### 7. Seed batching (new - no PyTorch reference)

vmap over a leading seed axis of every parameter and optimizer-state tree;
explicit JAX keys split per seed and per use, with each seed's stream
independent of how many seeds share the process; one shared offline dataset
on device; per-seed online buffers; one subprocess MuJoCo env per seed,
stepped in parallel; checks B1-B4 of the brief.

### 8. Prior art

`combined_jax` (around commit `b9981bf`) is an old JAX port of the combined
arm with a `--use_wm` flag. It was never validated against the PyTorch
code. Pieces may be reused, but every reused piece goes through the same
E1-E10 checks as new code.

## What one TD-MPC2 update launches (and what the JAX update must fuse)

Daniel's pod steady-state profile, pasted verbatim:

```
profile over 2000 offline + 2000 online steps (start_training 0):
  env_stepping                       6.4 s over   2000 calls
  training_updates                 102.4 s over   4000 calls
  world_model_updates              176.8 s over   2000 calls
  candidate_scoring                  3.3 s over    400 calls
  evaluation                        77.9 s over      2 calls
  evaluation_env_inside             64.4 s over  40000 calls (already inside evaluation above)
  evaluation_scoring_inside         12.3 s over   8000 calls (already inside evaluation above)
  wm_novelty_reference_inside        7.8 s over   2000 calls (already inside world_model_updates above)
  wm_replay_sampling_inside          2.6 s over   2002 calls (nearly all inside world_model_updates above; a few calls come from periodic diagnostics)
  other (loop, logging)             24.5 s
  wall total                       391.3 s

steady state per call (first 200 calls per section excluded; compile/warmup lives there):
  env_stepping                 median     3.23 ms | p90     3.47 ms over   1800 calls
  training_updates             median    25.17 ms | p90    27.12 ms over   3800 calls
  world_model_updates          median    86.51 ms | p90    89.96 ms over   1800 calls
  candidate_scoring            median     7.74 ms | p90     8.11 ms over    200 calls
  wm_novelty_reference_inside  median     3.83 ms | p90     4.15 ms over   1800 calls
  wm_replay_sampling_inside    median     1.24 ms | p90     1.66 ms over   1802 calls

online sections, raw sum: 288.9 s
estimated seconds per 10k ONLINE steps (steady-state median per call x the online call pattern, evaluation excluded; mean per call where a section has no steady-state sample): 732.0
evaluation: 77.9 s over 2 evaluation(s) of 20 episodes
```

Reading: world-model update median 86.51 ms, of which the nested sections
account for only ~5 ms (novelty reference 3.83 ms, replay sampling
1.24 ms). The remaining ~81 ms is the update itself; warmup is excluded
from the medians, so it is not compile time. Read in code, one
`TDMPC2Model.update` with this config (q_mode 'step', B=256, horizon H=5,
num_q=5, explore arm num_dyn=4) runs, in order:

1. `_td_target` (compiled, no_grad; agent.py:272-284): encoder forward on
   B*H=1280 rows, policy-prior forward on 1280 rows, target-Q forward on 2
   random heads - 3 network forwards.
2. `_losses` (compiled; agent.py:452-492): encoder forward on B rows, then
   a SEQUENTIAL Python loop over the H=5 rollout steps - each step a reward
   head forward, a q_logits forward (all 5 heads batched), a `next_all`
   forward (all 4 dynamics heads batched) plus two soft-CE losses and the
   consistency MSE, with the latent chained step to step. 1 + 15 network
   forwards, inherently sequential in H.
3. `update_novelty_reference` (explore arm only, UNCOMPILED, no_grad;
   agent.py:424-451): `.nonzero()` on the valid mask (device-to-host sync,
   data-dependent shape), then `path_disagreement`'s Python loop of 5 more
   sequential `next_all` forwards, ending in `.mean().item()` (second host
   sync). Pod-measured: 3.83 ms median (Daniel's paste).
4. `backward()` on the joint loss, `clip_grad_norm_` over all non-prior
   parameters, main Adam step (two param groups; agent.py:325-328, 110-123).
5. `_update_pi` (agent.py:567-606): Python loop toggling requires_grad on
   all 5 Q heads' parameters (eager, per-tensor), `_pi_loss` (compiled):
   prior forward on B*(H+1)=1536 rows + avg-of-2-heads Q forward,
   `RunningScale.update` (a quantile), then a SECOND backward, a second
   clip, and the prior's own Adam step.
6. `_soft_update_target` (agent.py:622-625): one fused `_foreach_lerp_`.

So one update is ~26 network forwards (each itself a chain of
Linear/LayerNorm/Mish kernels on small 256-row matrices), two separate
backward graphs, two gradient clips, two Adam steps, a quantile, and one
mid-update host sync, spread over five compiled islands
(`_td_target`, `_losses`, `_pi_loss`, plus eager glue) with eager optimizer
steps between them. On a fast GPU this is launch-bound, which is consistent
with ~81 ms that neither warmup nor the nested sections explain.

Design consequence for the port - the JAX update is ONE jitted function
per training step:

    update(params, opt_states, scale_state, novelty_ema, batch, key)
      -> (params, opt_states, scale_state, novelty_ema, metrics)

containing the TD target, the H-step rollout as `lax.scan`, all three
losses, the novelty-reference path (the EMA is a carried device scalar -
never `.item()`), one `jax.grad` for the joint loss and one for the prior
loss (with `stop_gradient` standing in for the requires_grad toggles and
detached rollout latents), both Adam updates, the gradient clips, the
quantile, and the target lerp. Metrics leave the device only every
`log_every` steps. The whole step then takes a leading seed axis under
`vmap`. XLA sees one graph, so there are no compiled-island boundaries,
no eager optimizer glue, and no per-update sync.

## Part B: numeric checks

Each row: trap | PyTorch | JAX | checked by. All checks ran in the local
sandbox JAX venv (CPU jax + CPU torch, matmul precision `highest`, float32
unless stated); the pod rerun comes at stop point 2.

| trap | PyTorch | JAX | checked by |
|---|---|---|---|
| LayerNorm eps | nn.LayerNorm default 1e-5 (sac_chunk_agent.py:40, model.py:129) and the explicit 1e-5 in EnsembleMLP (model.py:212) | nets.py LN_EPS=1e-5 everywhere (flax's 1e-6 is NOT used - no flax) | E1 |
| GELU | nn.GELU() exact erf (sac_chunk_agent.py:36) | jax.nn.gelu(approximate=False) (nets.py gelu; jax's default is the tanh approximation) | E1 |
| Mish | nn.Mish / F.mish (model.py:130, 213) | x*tanh(softplus(x)) (nets.py mish) | E1 |
| QC init | Xavier-uniform weight + zero bias on every Dense (sac_chunk_agent.py:20-28) | qc_init_linear (nets.py) | by construction; E1/E2/E3 run on converted weights |
| TD-MPC2 init | trunc_normal std 0.02, ABSOLUTE bounds [-2,2] = +/-100 sigma, zero bias; reward/Q output layers zeroed; target copied after zeroing (model.py:96-102, 270-282) | tdmpc_init_linear / ensemble_init / tdmpc_nets_init (nets.py) | by construction (same effective distribution); equivalence checks use converted weights |
| Adam | torch formula: denom = sqrt(v)/sqrt(1-b2^t) + eps, step lr/(1-b1^t); bias corrections in PYTHON double | optim.adam_step, bias corrections via -expm1(t*log(b)) in the widest dtype (a traced f32 pow lost ~1e-5 rel through 1-b2^t and failed E3-float64 until fixed) | E3 float64 (worst 7.4e-9); isolated 1-tensor test |
| eps placement | torch adds eps AFTER the bias-corrected sqrt | same (optax.adam differs; not used) | E3 float64 |
| grad clip | clip_grad_norm_: global L2, scale max_norm/(norm+1e-6) iff norm>max_norm, over the main group (agent.py:327) and pi_net (:604) separately; QC has NO clipping | optim.clip_by_global_norm at the same two sites; none in qc.py | E3 |
| per-module lr | encoder lr*enc_lr_scale, rest lr, prior own Adam eps 1e-5 (agent.py:110-123) | wm.py wm_update: two adam_step calls + pi adam eps 1e-5 | E3 float64 |
| target updates | QC polyak tau 0.005 (sac_chunk_agent.py:458-461); WM lerp tau 0.01 (agent.py:622-625), target heads never trained, never dropout (model.py:280-290) | qc.py / wm.py, dropout masks never applied to target heads (nets.py q_logits) | E3 |
| two-hot / symlog | model.py:37-78 incl. the (idx+1)%num_bins wrap, bins linspace(-10,10,101) | nets.py symlog/two_hot/from_two_hot/soft_ce | E2 (losses), E3 |
| ensemble aggregation per call site | TD target: min of 2 RANDOM target heads (agent.py:281-282); prior loss: avg of 2 random heads (:539); QC q_agg: mean of all (chunk_target_values :198, actor Q term :255) | same sites; the random head picks are explicit idx inputs | E2, E3 |
| flow discretisation | 10 Euler steps, t=i/flow_steps, velocity DIVIDED by flow_steps, one clip at the end, no_grad target (sac_chunk_agent.py:167-178) | qc.py flow_actions + stop_gradient | E1 (flow row), E2, E3 |
| one-step actor noise | standard normal (B, chunk_dim) (:153-154); eval samples noise too (:181-190) | explicit noise inputs | E1, E3 |
| action clipping | clamp +/-1 at sample_chunk and flow end; distill on UNCLIPPED output, Q term on CLIPPED (:159-164, 408-418) | qc.py qc_losses | E1, E2, E3 |
| obs normalisation | none (raw observations everywhere) | none | read in code |
| chunk flattening | slot-major reshape(B, h*action_dim) (replay.py:166) | jax_engine/replay.py gather_chunks | E7 (bitwise) |
| ring semantics at full capacity | capacity = max(cfg 2M, dataset+1) (experiment.py:237); cursor starts at dataset %% capacity, size = max(idx, size) (replay.py:80-81, 111-112) | jax_engine/replay.py: shared offline region + per-seed overlay reproducing the exact ring | E7 (bitwise, both regimes) |
| dropout | Q ensemble first hidden layer only, p=0.01, train mode only (model.py:205-206); the masks are the only stochastic difference between eval and train forwards | explicit dropout_mask inputs; harness replays torch's masks | E2, E3 |
| discount / chunk_len / alpha / best-of-16 / q_agg | gamma 0.99, chunk_len 5, alpha 300, select_n 16, q_agg mean (configs.yaml) | same config keys consumed | config read; selection port pending |
| matmul precision | torch set_float32_matmul_precision('highest') in every check | jax_default_matmul_precision 'highest' | all checks |
| RunningScale | 5-95% quantile span (torch.quantile linear interpolation), clamp min 1, EMA tau, isfinite guard, input cast to f32 (agent.py:20-44) | wm.py running_scale_update (same f32 cast) | E3 |
| novelty reference | nonzero-gather + .item() EMA (agent.py:424-450) | mask-weighted mean, EMA as carried scalar (identical value - path_disagreement is row-wise) | E3 (wm/novelty_ema row) |

### KNOWN ISSUE (ruled 2026-12-11): ring wrap disables online_frac -- fix AFTER the kill test

**UPDATE (ruled 2026-12-14): superseded -- the online_frac option was
REMOVED instead of fixed.** Daniel ruled that uniform sampling over the
buffer (the official QC rule) is the intended behaviour: the
`chunk.online_frac` / `tdmpc.online_frac` keys, the balanced-sampling
branch of the start-index draw and the `replay/online_batch_frac` logging
were removed from the JAX engine, the sac_chunked reference path and the
fast engine. The capacity rule and ring-wrap behaviour are unchanged. For
the kill-test geometry (3M dataset, capacity = dataset + 1) this is a
proven no-op: `jax_engine/checks/uniform_sampling_removal.py` shows the
old and new draws bitwise identical with identical generators wherever
the online region is empty, and a 2k-online-step before/after run on
cube-triple-play-singletask-task4-v0 gave identical losses, episode CSVs
and byte-identical checkpoints (recorded in that commit's message). The
planned per-seed-online-ring fix below is therefore dropped.

Daniel's ruling: the kill test keeps everything exactly as the reference
ran, wrap and silent uniform fallback included (arms control vs
explore_v1, 6 seeds, 5-of-6 rule, no new arm). The finding is recorded
here as a known issue; the planned fix -- to be implemented only after
the kill test -- is to give the WORLD MODEL's window sampling a real 50%
online share via a separate per-seed online ring, leaving critic/actor
sampling unchanged.

Upstream check (the official QC repo, github.com/ColinQiyangLi/qc,
cloned 2026-12-11, default branch): the ring semantics are IDENTICAL to
this repo's --
- main.py:30 defaults `buffer_size` to 2,000,000, and main.py:205-206
  sizes the buffer as
  `ReplayBuffer.create_from_initial_dataset(..., size=max(FLAGS.buffer_size, train_dataset.size + 1))`;
- utils/datasets.py:215 starts the write pointer AT the dataset size
  (`dataset.size = dataset.pointer = get_size(init_dataset)`);
- utils/datasets.py:225-233 `add_transition` does
  `self.pointer = (self.pointer + 1) % self.max_size;
  self.size = max(self.pointer, self.size)` -- so with a >=2M dataset the
  pointer wraps to 0 after one add, online transitions overwrite the
  oldest offline slots, `size` never grows, and the first online
  transition (at the dataset-size slot) is never sampled.
So sac_chunked/replay.py faithfully mirrors upstream QC. The
`online_frac` knob is THIS repo's addition (upstream has none); its
silent fallback to uniform in the wrap regime is the local consequence
of those upstream semantics.

### A reference behavior worth knowing (read in code, E7-verified)

When the dataset has at least `chunk.replay_capacity` (2M) rows, the
capacity rule `max(2M, dataset+1)` makes the ring wrap after ONE online
add: the write cursor lands back at slot 0, `size` never grows past the
dataset, so (a) the online region `[offline_size, size - span]` is empty
forever and EVERY `online_frac` - including `tdmpc.online_frac 0.5` -
falls back to uniform (replay.py:137-142), (b) online transitions
OVERWRITE the oldest offline slots and are reachable only there, and (c)
the very first online transition (the slot at `dataset` index) is never
sampled at all, because `size` stays at the dataset length. If the
official cube-triple npz really holds 3M transitions (the brief says so;
the sandbox copy is a truncated 150k-row stand-in with a different hash,
so it cannot confirm), the reference runs - the Sep 15 explore run
included - operated in this regime, and the port reproduces it exactly
(E7 'wrap'). Flagged for Daniel at stop point 2; the port CHANGES NOTHING
about it.

### Check results so far (local sandbox, CPU; pod rerun at stop point 2)

- E1 PASSED: worst network td_q_values at rel 1.45e-6 (bound 1e-5),
  converter round-trip bitwise exact.
- E2 PASSED: worst tensor wm/encoder blocks[0] w at rel 2.64e-6
  (bound 1e-4).
- E3: PASSED per Daniel's ruling (2026-12-10) via the float64 run - same
  code path, bound untouched: worst rel 7.4e-9. The float32 full
  comparison fails at rel 3.6e-3 (context, see below). The restricted
  float32 comparison the ruling asked for as supporting evidence, pasted
  from the check (it shows the eps-term sensitivity decaying with the
  threshold rather than vanishing at 1e-6):

  ```
  E3 RESTRICTED (supporting evidence per the E3 ruling): only elements with torch |g| above a threshold; target nets excluded - they are polyak mixes of checked tensors:
    |g| > 1e-06: worst wm/pi_net['blocks'][0]['b'] rel diff 0.0006447 over 106 tensors
    |g| > 1e-05: worst wm/pi_net['blocks'][0]['b'] rel diff 0.0001928 over 106 tensors
    |g| > 0.0001: worst wm/pi_net['blocks'][0]['b'] rel diff 1.049e-05 over 106 tensors
  ```

  Why it decays instead of passing at 1e-6: for |g| well above eps the
  first Adam step is lr*(1 - eps/|g|)*sign(g), so an elementwise relative
  gradient perturbation delta shifts the step by about (eps/|g|)*delta -
  at |g|=1e-6 the eps-term is still 1% of the step and float32 gradient
  noise (~3e-9 absolute, E2-verified) moves it by ~1e-3 relative. E4
  stays float32 exactly as specified per the same ruling.

- E4 PASSED in float32 as specified: 300 interleaved updates on fixed
  batches and scripted noise; worst per-update metric in updates 1-100:
  qc_critic_q at rel 1.52e-5 (bound 1e-3); no jump after 100 (blocks
  101-200 and 201-300 stay at or below the first block). Full curve in
  e4_curve.csv.
- E5 PASSED: 200/200 chosen indices on BOTH the control/eval path and the
  explore path (beta 1, g 1, nu active on 91% of candidates); bonus
  values agree to rel 1.2e-3 of each decision's max |bonus| (reported;
  the chosen indices are the pass condition).
- E6 PASSED: 1000/1000 identical bandit arm choices over four return
  regimes (337 arm switches exercised).
- E7 PASSED: bitwise-identical replay batches for identical index draws
  in BOTH capacity regimes (wrap and roomy), identical host start draws
  from identical generators, seed isolation bitwise.
- E8 PASSED: beta-0 explore arm = control, 300/300 decisions (index ==
  critic argmax, chunks bitwise).
- E9 PASSED: save at update 50, load, continue to 100: bitwise identical
  to the uninterrupted run (params, optimizer states, scale, novelty
  EMA; replay generator states restored).
- E10 PASSED: the PyTorch suite in the training env:
  `63 passed, 31 warnings in 106.21s`.
- B1 env half PASSED: 50 online env steps, seed 3 alone vs inside 6
  seeds -- selected chunks, executed actions and stored transitions
  bitwise identical.
- B1 update half: PASSED per Daniel's ruling (2026-12-11, option 1) --
  the independence evidence is B2 (bitwise no-cross-talk) plus the
  bitwise-identical forward losses and the bitwise env half; the
  update-half numbers (max param rel diff 2.32e-4 after 300 updates,
  2.5e-5 after one) are recorded as the known width-compilation
  residual: XLA compiles different backward/optimizer kernels for a
  batch-1 vs a batch-6 vmap, whose float32 noise Adam's early steps
  amplify on near-zero-gradient elements (the E3 mechanism, intra-JAX;
  gradient tensors differ at ~6e-7 relative, only the one-step actor and
  encoder move). Both kill-test arms run at the SAME width, so the
  residual does not affect the comparison.
- B2 PASSED: perturbing seed 0's batch leaves seed 1 bitwise unchanged.
- B3: jit cache sizes pasted with the check output; no growth across
  repeated steps.

### E3 float32: the framework difference, named

Gradients at the failing update match to rel 1.7e-6 (E2 on the same
batch/noise). The divergence enters at Adam's FIRST step, which computes
g/(|g|+eps): for elements whose true gradient is numerically zero, the two
frameworks' float32 reduction orders leave opposite-signed noise
(measured worst element: g_torch=-3.86e-08 vs g_jax=+1.50e-09), and the
step turns that sign into a full +/-lr move (measured param diff 2.78e-4
with lr 3e-4). Separately, applying the JAX Adam to torch's own gradients
reproduces torch's step to rel 6.9e-6 (<1e-5), so the optimizer itself is
not the source. In float64 the noise floor drops below the eps scale and
the whole check passes at 7.4e-9. This is inherent to comparing two
float32 implementations through a first Adam step, not a porting error.

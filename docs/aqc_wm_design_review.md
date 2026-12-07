# Design review: AQC plus world-model reconsideration of chunk commitments

Written before any implementation code, as the brief's Part 9.1 requires.
References: the AQC paper (arXiv 2605.05544, "Adaptive Q-Chunking for
Offline-to-Online Reinforcement Learning", Gireesh, Ju and Wang, read in
full from the PDF Daniel supplied — Sections 3-5, Algorithm 1, Appendix A,
Tables 4, 5 and 7), the QC reference code (`github.com/ColinQiyangLi/qc`
at `48283b4`), Daniel's validated PyTorch port of QC (restored from
`3ed6315^`), and the brief. The paper links no public AQC code (abstract,
conclusion and appendices carry no repository link, and a fresh web search
on 2026-12-07 found none), so the implementation follows the paper first
and QC's code where the paper copies QC's settings.

## 1. The signals that change decisions

Four signals change what the robot does: AQC's standardized per-scale
advantage (which chunk and commitment length to start), the planned
checkpoint (where a commitment is scheduled to stop early), the surprise
trigger (whether to stop it right now), and the continuation's win at a
reconsideration (whether to keep going). For each: what it is compared
against, how it behaves in the four corner cases, whether it can fire at
a fixed rate, and whether turning it off reduces exactly to AQC.

### 1.1 AQC's standardized per-scale advantage (paper eq. 10 and 16)

score(k, candidate) = (critic at scale k on (state, first k actions) −
value function at scale k at the state) ÷ discount^k, then z-scored
across the candidates within each scale, argmax over (scale, candidate).

1. **Compared against:** two references, both free of the agent's recent
   decision history. The per-scale value function V^k is a learned
   expectile baseline trained on the same replay batches as the critics —
   it moves with the data distribution, slowly, exactly as the critics
   do, never with "the last few decisions". The z-score is computed
   across the current candidate set only: the reference is the 32 (or 33)
   candidates in front of the selector at this decision, not a running
   statistic.
2. **Corner cases.** The world model plays no part in this signal. When
   the policy is near-perfect, all candidates are near-equal, raw
   advantages approach zero everywhere, and the z-scored argmax becomes a
   near-uniform choice among near-equal candidates — the paper's
   Proposition 5.1 argues this is the right failure mode (an unbiased
   near-random choice instead of a systematically biased one). When the
   policy is terrible, the advantage still ranks candidates relative to
   the behaviour baseline at each scale, so the selection remains
   meaningful wherever the critics are.
3. **Fixed rate:** this is a selection rule, not a trigger — it picks
   exactly one (scale, candidate) per decision by construction, so "rate"
   does not apply. Nothing in it renormalizes over time.
4. **Reduction:** with K = {h}, the z-score is monotone within the single
   scale, so the argmax equals QC's best-of-N under the long critic
   (checked by T1). With `aqc.score_normalization: none`, eq. 10 is used
   raw.

**Cancellation note (for T6):** within one scale, subtracting V^k and
dividing by discount^k shift and scale every candidate identically, so
after standardization they cancel up to ε: with standardization on, the
selection is in practice an argmax of z-scored partial-critic values, and
the V^k networks affect the executed behaviour only when
`aqc.score_normalization: none`. The formula is still implemented as
written, for fidelity, and the paper's own z-score ablation (its Figure
12) shows the standardization itself is what carries the multi-scale
comparison.

### 1.2 The planned checkpoint (Part 5.3)

At commitment start, imagine the chosen k* actions; stop at the first
imagined step i whose ensemble disagreement exceeds the offline threshold
for depth i.

1. **Compared against:** an absolute per-depth threshold — the 99th
   percentile of disagreement at that same depth, measured by imagining
   real offline action sequences from their real start states, over
   windows drawn only from the fixed offline dataset (replay indices
   [0, offline_size)). The threshold moves only because the world model's
   weights move; the measuring stick (the offline data) never does, and
   the agent's own online behaviour never enters it.
2. **Corner cases.** World model perfect (zero disagreement everywhere):
   no step exceeds any threshold, zero planned checkpoints, pure
   open-loop AQC (check L2). World model useless (huge disagreement
   everywhere): every first step is flagged, every commitment is cut to
   one step, and the system degenerates to closed-loop AQC that re-selects
   every step — more compute, but never worse-informed than AQC itself,
   because the critics still make every choice (check L3). Policy
   perfect: it visits familiar, well-modelled states, disagreement stays
   at offline-typical levels, triggers stay near the calibrated 1% and
   commitments run long. Policy terrible: it visits states the model has
   not learned, disagreement rises above the offline percentile, and
   commitments are cut short exactly where blind execution is least
   justified.
3. **Fixed rate:** no. The threshold is an absolute number per depth. If
   online transitions are as predictable as typical offline data, about
   1% of imagined steps exceed it; if the model predicts perfectly, 0%;
   if the world has left the model behind, up to 100%. Nothing
   renormalizes the rate (check L4, including the deliberate
   counter-example).
4. **Reduction:** `wm.planned_checkpoints: False` removes the trigger
   entirely; with both triggers off, no reconsideration path ever runs
   and the executed actions equal plain AQC's bit for bit (checks L1 and
   W1).

### 1.3 The surprise trigger (Part 5.4)

After each real mid-commitment step, compare the distance between the
model's one-step prediction and the encoded real observation against the
offline surprise threshold.

1. **Compared against:** the 99th percentile of the same one-step
   surprise over random offline transitions inside episodes — again an
   absolute threshold from the fixed offline dataset only.
2. **Corner cases:** the same shape as 1.2. Perfect model: zero
   surprise, zero triggers (L2). Useless model: every mid-chunk step
   triggers; the run completes as every-step reconsideration (L3).
   Perfect policy: familiar states, offline-typical surprise, ~1%
   trigger rate. Terrible policy: out-of-distribution states, high
   surprise, frequent reconsideration where it is most needed.
3. **Fixed rate:** no, for the same reason as 1.2 (check L4).
4. **Reduction:** `wm.surprise: False` removes it; with both triggers
   off, bit-identical to AQC (L1, W1).

### 1.4 The continuation's win at a reconsideration (Part 5.6)

1. **Compared against:** 32 fresh behaviour-policy candidates, scored by
   AQC's own rule at the real current state. The reference is the current
   candidate set under the same critics used everywhere else — no history,
   no separate value estimate, and the world model contributes nothing to
   the scores (its only contributions are the timing of the
   reconsideration and, under `wm.tail: proposer`, the never-executed tail
   that makes the continuation scorable at full length).
2. **Corner cases.** World model perfect: reconsiderations are rare; when
   one fires, the proposer tail is imagined at an accurate end latent, so
   the continuation competes fairly. World model useless: reconsideration
   happens constantly, but the continuation still wins only when AQC's
   critics rank it best — a bad world model can waste compute, it cannot
   inject a value opinion. Policy perfect: the continuation was drawn
   from that same policy moments earlier, so it usually wins and
   behaviour approaches open-loop AQC. Policy terrible: fresh draws
   replace stale chunks often, giving the critics more chances to
   correct course.
3. **Fixed rate:** the continuation win rate is an outcome of critic
   comparisons, logged as `commit/continuation_win_rate`, never a quota;
   nothing adjusts anything to hold it anywhere.
4. **Reduction:** the continuation exists only at reconsiderations;
   with triggers off there are none, and plain AQC decisions never see
   it (L1).

## 2. Simulator note (Part 5.5)

These simulators are deterministic, so "surprise" measures model error,
not randomness in the world. The method's claim is therefore: reconsider
where the model is out of its depth, which is likely where the critic is
too, since both are trained on the same data. The quick test's
random-matched control (`aqc_random`, reconsidering at the same measured
rate but at random moments) and the every-step control
(`aqc_every_step`) test exactly whether that targeting matters: if
`aqc_wm` beats `aqc_random`, the moments carry information; if
`aqc_every_step` matches `aqc_wm`, the world model is only saving
compute, and that is reported as such.

## 3. How the design addresses AQC's listed limitations (Part 6)

| AQC limitation (Appendix A) | What this design does |
|---|---|
| Chunk sizes K are fixed and hand-chosen | Realized commitment lengths can end at any step from 1 to h, because a planned checkpoint or a surprise can end a commitment early. The critics still only score scales in K; the realized-length histogram (`commit/realized_commitment_mean` and the wandb histogram) shows what is actually executed. |
| Chunks run open-loop; closed-loop execution left to future work | The main target. Commitments are reconsidered from real observations when the world model flags them, and AQC's own critics decide what happens next. The world model supplies timing only, never values. |
| Critic training cost grows with the number of scales | Tested, not claimed: the quick test's `qc_wm` mode (K = {h}, which is QC's selection, plus both triggers) against `aqc`, and `train_aqc_wm.py --aqc.scales=[5]` for a real run. If the single-scale variant matches full AQC, the extra critics can be dropped. |
| Depends on the behaviour policy's diversity; standardizing is fragile with small N or a shifting policy | Not addressed. The continuation adds one candidate to 32; everything else about candidate generation and z-scoring is AQC's, with its fragilities intact. |

## 4. The past-mistakes checklist (Part 9.1)

1. **A signal ranked against the agent's own recent history, which fires
   at a fixed rate forever.** Every threshold here is an absolute
   percentile of the fixed offline dataset; online data and the agent's
   decisions never enter calibration. L4 additionally implements the
   forbidden rank-based alternative inside the test and shows it fails
   the zero-error case, proving the test suite can catch the old flaw.
2. **Comparing uncertainty at different imagination depths against one
   reference.** There is one threshold per depth i = 1..h, each
   calibrated from offline windows imagined to that same depth (L8 tests
   with per-depth thresholds that differ).
3. **Off-by-one errors in chunk positions.** The continuation's first
   action is the current chunk's action at position j after j executed
   actions (L5, for every j); prefix pooling at every k is checked
   against a slow plain-Python loop, including boundary-crossing windows
   (T2); the controller executes exactly k* actions (T7).
4. **A shared random generator silently changing the baseline's random
   stream.** AQC owns its torch and numpy generators, seeded from
   `--seed`; the world model and proposer own separate generators. W1
   requires AQC's training bit-identical with the world model training
   alongside; the quick test re-seeds AQC's sampling generator per
   episode identically in every mode.
5. **Asking the world model to rank near-identical candidates by
   value.** The world model never scores, ranks or estimates value for
   any candidate. It decides only when AQC's own selection re-runs. The
   proposer tail is scored by AQC's critics like everything else, and is
   never executed (L7).
6. **Calibrating with networks in training mode.** Calibration runs
   under no-grad with the world model in evaluation mode, every
   `wm.calibrate_every` model updates; L9 asserts evaluation changes no
   calibration statistic, replay entry or training-owned generator.
7. **Reversed expectile weighting.** The loss is |κ − 1[residual < 0]| ×
   residual² with κ = 0.9: positive residuals weigh 9× more, so the
   value settles above the mean. T4 fits the closed-form 0.9 expectile
   of a fixed sample and requires convergence above the mean.
8. **Bootstrapping with discount^h where discount^k is needed.** The
   partial critic's target is discounted reward over the first k steps +
   discount^k × termination mask at k × target V^h at the state after k
   steps (paper eq. 14). T3 checks the power and the mask on a
   hand-written window.
9. **Windows crossing episode boundaries without validity masks.** Every
   loss is masked by validity at its own prefix length, with the same
   pooling, termination-mask and validity rules as
   `sac_chunked/chunk_utils.py pool_chunk_np`; calibration windows for
   depth thresholds are drawn so they do not cross episode boundaries;
   T2 includes crossing windows on purpose.
10. **Code-level defaults silently overriding a missing config key.**
    Every new config key is read through a loader that raises an error
    naming the key when it is missing from `configs.yaml`. No `.get(key,
    default)` for any new key.

## 5. Decisions the paper leaves open (proposed, pending Daniel's answer)

Collected here so the review is complete; the same list goes to Daniel in
one message, each with the proposed value. (1) 32 behaviour-policy
samples at act time and inside the long critic's target (QC's default;
the paper's Appendix D states N = 32 for inference without pinning the
target's N). (2) Critic heads averaged (QC's `q_agg='mean'`). (3) 2 heads
for the partial critics (Table 4's ensemble size, stated only for the
main critic). (4) Layer norm on all critics and value functions, none on
the behaviour policy (QC's architecture). (5) z-score ε = 1e-6, added to
the population standard deviation as the paper's eq. 16 writes it.
(6) Replay protocol: QC's (online transitions into the offline-seeded
ring buffer, uniform sampling, capacity rule from `f8d813e`); the paper
says only "mixed offline-online batches". (7) Optimizer: Adam (QC's
code), though the paper's Table 4 says AdamW with no weight decay given;
`aqc.optimizer: adamw` offered with weight decay 1e-4. (8) The long
critic's target: argmax under the online critic evaluated on the target
critic (QC's code), though the paper writes the max over the target
critic; `aqc.target_argmax: online|target` exposes both. (9) Tie-breaking
in the selection argmax: by scale in the order K is listed, then by
candidate index (the paper does not mention ties). (10) The flow-matching
loss masked per position by step validity (the paper's eq. 5 writes no
mask; the dataset windows need one at episode boundaries, and the
validated QC port already does this). (11) No target copies for the
per-scale value functions V^k: nothing bootstraps from them (eq. 15
targets the TARGET partial critic; selection uses the online V^k), and
the paper lists EMA targets only for the critics and V^h.

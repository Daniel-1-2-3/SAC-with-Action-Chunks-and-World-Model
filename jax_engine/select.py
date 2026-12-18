""" Best-of-N chunk selection and the explore bonus, ported from
    wm/chunk_selector.py (score_candidates :242-258, select :260-306,
    _select_uncertainty_scaled :308-436, _candidate_disagreement :438-444,
    bandit begin_episode :153-208, report_episode_return :120-134,
    gate :210-214).

    The kill test's configuration is what is ported (and asserted):
    candidate_source 'actor', novelty 'model', novelty_at 'path',
    bonus_scale 'spread', use_rel_unc False, controller 'bandit',
    rollout_chunks 1, q_agg 'mean'. The per-decision maths is pure and
    jittable; the bandit is episode-level host state (one tiny object per
    seed), exactly the reference's numpy logic.

    Candidate noise is an explicit (n, chunk_dim) input: training draws it
    from a jax key, the equivalence harness replays torch's draw.
"""

import jax.numpy as jnp
import numpy as np

from jax_engine import nets as jn
from jax_engine import qc as jqc
from jax_engine import wm as jwm


def score_candidates(params, feat, cand_noise, q_agg='mean'):
    """ chunk_selector.score_candidates (:242-258), candidate_source
        'actor': n one-step samples at the same state, scored by the online
        QC critic. feat (obs_dim,) or (1, obs_dim). Returns
        (cands (n, chunk_dim), qs (ensemble, n, 1), critic_score (n,)). """
    n = cand_noise.shape[0]
    feat_n = jnp.broadcast_to(feat.reshape(1, -1), (n, feat.shape[-1]))
    cands = jnp.clip(jn.actor_vf_apply(params['actor_onestep_flow'], feat_n,
                                       cand_noise), -1.0, 1.0)
    qs = jn.critic_apply(params['critic'], feat_n, cands)
    critic_score = jqc.agg(qs, q_agg).squeeze(-1)
    return cands, qs, critic_score


def score_candidates_bc(params, feat, cand_noise, q_agg='mean',
                        flow_steps=10):
    """ The qc arm's candidates (official sample_actions, actor_type
        'best-of-n', acfql.py:180-196; the torch selector's
        candidate_source 'bc'): n chunks from the BC flow policy (noise ->
        Euler flow_steps -> clip, inside flow_actions), scored by the
        online critic exactly as score_candidates scores actor samples.
        Same return shape. """
    n = cand_noise.shape[0]
    feat_n = jnp.broadcast_to(feat.reshape(1, -1), (n, feat.shape[-1]))
    cands = jqc.flow_actions_flax(params['actor_bc_flow'], feat_n,
                                  cand_noise, flow_steps)
    qs = jn.critic_apply_flax(params['critic'], feat_n, cands)
    critic_score = jqc.agg(qs, q_agg).squeeze(-1)
    return cands, qs, critic_score


def explore_bonus(wm_params, feat_n, cands, qs, critic_score, novelty_ema,
                  g, beta, nu_cap, chunk_len, action_dim):
    """ _select_uncertainty_scaled's scoring (:349-369) for bonus_scale
        'spread', novelty 'model', use_rel_unc False:

            bonus_i = beta * g * sigma_Q * nu_i
            nu_i    = clamp(d_i / max(ema, 1e-10) - 1, 0, nu_cap)
            sigma_Q = population std of the n critic scores

        d_i is path_disagreement over the candidate's own actions from the
        encoded real state (:438-444). Returns (score, bonus, nu, aux);
        aux carries per-decision diagnostics (log-only, nothing reads it
        back into scoring). """
    n = cands.shape[0]
    acts = cands.reshape(n, chunk_len, action_dim)
    z = jn.encode(wm_params, feat_n)
    d = jwm.path_disagreement(wm_params, z, acts)
    ratio = d / jnp.maximum(novelty_ema, 1e-10)
    nu = jnp.clip(ratio - 1.0, 0.0, nu_cap)
    sigma_q = critic_score.std()
    bonus = beta * g * sigma_q * nu
    aux = {'sigma_q': sigma_q, 'd_mean': d.mean(),
           'ratio_mean': ratio.mean(), 'nu_mean': nu.mean(),
           'nu_max': nu.max(),
           'nu_frac_active': (nu > 0.0).mean(),
           'nu_frac_saturated': (nu >= nu_cap).mean()}
    return critic_score + bonus, bonus, nu, aux


def disagreement_bonus(wm_params, feat_n, cands, critic_score, w, g,
                       chunk_len, action_dim):
    """ novelty_mode 'disagreement': the standard ensemble-disagreement
        bonus (ICM, Pathak et al. 2017; Disagreement, Pathak et al. 2019;
        Plan2Explore, Sekar et al. 2020):

            bonus_i = g * w * d_i

        d_i is EXACTLY the ref_ratio mode's path_disagreement (same heads,
        same imagined path, same reductions); w is the fixed per-seed
        calibration weight beta * sigma_Q0 / d0, computed once when online
        training starts and never updated. No d_ref, no '-1', no cap and
        no sigma_Q in the score, so the bonus can only fade as the heads
        learn the visited states (which wm_online_frac provides).
        Returns (score, bonus, d, aux); aux mirrors explore_bonus's keys
        (log-only), with the ratio/nu fields NaN -- they do not exist in
        this mode. """
    n = cands.shape[0]
    acts = cands.reshape(n, chunk_len, action_dim)
    z = jn.encode(wm_params, feat_n)
    d = jwm.path_disagreement(wm_params, z, acts)
    bonus = g * w * d
    nan = jnp.full((), jnp.nan)
    aux = {'sigma_q': critic_score.std(), 'd_mean': d.mean(),
           'ratio_mean': nan, 'nu_mean': nan, 'nu_max': nan,
           'nu_frac_active': (d > 0.0).mean(), 'nu_frac_saturated': nan}
    return critic_score + bonus, bonus, d, aux


def select_index(params, wm_params, feat, cand_noise, novelty_ema, g, cfg,
                 collecting=True):
    """ One decision (select :260-306): the executed candidate's index.
        beta == 0, eval, or collecting=False -> pure critic argmax (the
        control arm / eval path: bit-identical scoring, no model call).
        torch.argmax and jnp.argmax both take the FIRST maximum, so ties
        resolve identically. """
    cands, qs, critic_score = score_candidates(params, feat, cand_noise,
                                               cfg['q_agg'])
    if cfg['beta'] > 0.0 and collecting:
        n = cands.shape[0]
        feat_n = jnp.broadcast_to(feat.reshape(1, -1), (n, feat.shape[-1]))
        score, _, _, _ = explore_bonus(wm_params, feat_n, cands, qs,
                                    critic_score, novelty_ema, g,
                                    cfg['beta'], cfg['nu_cap'],
                                    cfg['chunk_len'], cfg['action_dim'])
        return jnp.argmax(score), cands
    return jnp.argmax(critic_score), cands


class AlwaysOn:
    """ controller 'always': the bonus gate is 1 for EVERY collection
        episode -- no bandit exists, nothing is consulted or updated, and
        eval stays bonus-off exactly as before (the eval path never reads
        the gate). Same surface as EpisodeBandit where the loop touches
        it, so episodes.csv keeps its beta_active column (always 1.0). """

    gate = 1.0

    def begin_episode(self):
        pass

    def report_episode_return(self, ep_return):
        pass


class EpisodeBandit:
    """ The episode-level explore/exploit bandit (controller 'bandit'),
        verbatim from chunk_selector.py: report_episode_return :132-134,
        begin_episode :181-200, gate :212-213. Host-side state, one per
        seed; numpy only -- and RNG-free: begin_episode is a deterministic
        UCB rule (ties take arm 1), so the bandit never consumes any
        random stream. """

    def __init__(self, window, c):
        self.window = int(window)
        self.c = float(c)
        self.pulls = []
        self.arm = 1

    def report_episode_return(self, ep_return):
        self.pulls.append((self.arm, float(ep_return)))

    def begin_episode(self):
        window = self.pulls[-self.window:]
        n_total = len(window)
        means, counts = {}, {}
        for k in (0, 1):
            rs = [r for a, r in window if a == k]
            counts[k] = len(rs)
            if rs:
                means[k] = float(np.mean(rs))
        untried = [k for k in (0, 1) if counts[k] == 0]
        if untried:
            arm = untried[0]
        else:
            rets = np.asarray([r for _, r in window])
            rng_ = max(float(rets.max() - rets.min()), 1e-8)
            score = {k: means[k] / rng_
                     + self.c * np.sqrt(2.0 * np.log(n_total) / counts[k])
                     for k in (0, 1)}
            arm = 1 if score[1] >= score[0] else 0
        self.arm = int(arm)
        return self.arm

    @property
    def gate(self):
        return float(self.arm)

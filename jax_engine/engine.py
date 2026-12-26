""" The seed-batched training core: all parameters and optimizer states
    carry a leading seed axis, and one jitted step updates every seed with
    jax.vmap. The randomness the reference drew implicitly (candidate and
    flow noises, dropout masks, random Q-head picks) is drawn here from
    explicit jax keys, split per seed and per use, so each seed's stream
    depends only on its own key -- never on how many seeds share the
    process (checks B1/B2).

    Mirrors the update cadence of sac_chunked/experiment.py:306-434: one QC
    update per step (utd_ratio 1), one world-model update every
    tdmpc.train_every steps, target polyak after each QC update.
"""

import pickle

import jax
import jax.numpy as jnp
import numpy as np

from jax_engine import nets as jn
from jax_engine import novelty as jnov
from jax_engine import optim
from jax_engine import qc as jqc
from jax_engine import select as js
from jax_engine import wm as jwm


def init_seed(key, obs_dim, action_dim, qc_cfg, wm_cfg, num_dyn):
    """ One seed's parameters and optimizer states (fresh init; the
        reference inits from torch RNG, so cross-engine runs compare
        BEHAVIOR, not weights). """
    k_qc, k_wm = jax.random.split(key)
    ka, kb, kc = jax.random.split(k_qc, 3)
    chunk_dim = action_dim * qc_cfg['chunk_len']
    qc_params = {
        'actor_bc_flow': jn.qc_mlp_init(
            ka, obs_dim + chunk_dim + 1, qc_cfg['hidden_dim'],
            qc_cfg['num_layers'], chunk_dim, layer_norm=False),
        'actor_onestep_flow': jn.qc_mlp_init(
            kb, obs_dim + chunk_dim, qc_cfg['hidden_dim'],
            qc_cfg['num_layers'], chunk_dim, layer_norm=False),
        'critic': {'members': [
            jn.qc_mlp_init(k, obs_dim + chunk_dim, qc_cfg['hidden_dim'],
                           qc_cfg['num_layers'], 1, layer_norm=True)
            for k in jax.random.split(kc, qc_cfg['ensemble'])]},
    }
    qc_params['critic_target'] = jax.tree.map(lambda x: x,
                                              qc_params['critic'])
    wm_params = jn.tdmpc_nets_init(
        k_wm, obs_dim, action_dim, latent_dim=512, mlp_dim=wm_cfg['mlp_dim'],
        enc_dim=256, enc_layers=2, simnorm_dim=8, num_q=wm_cfg['num_q'],
        num_bins=wm_cfg['num_bins'], vmin=wm_cfg['vmin'],
        vmax=wm_cfg['vmax'], num_dyn=num_dyn)
    opt = {
        'qc': {'actor': optim.adam_init({
                   'actor_bc_flow': qc_params['actor_bc_flow'],
                   'actor_onestep_flow': qc_params['actor_onestep_flow']}),
               'critic': optim.adam_init(qc_params['critic'])},
        'wm': {'main_enc': optim.adam_init(wm_params['encoder']),
               'main_rest': optim.adam_init(
                   {k: wm_params[k] for k in ('dynamics', 'reward', 'Qs')}),
               'pi': optim.adam_init(wm_params['pi_net'])},
    }
    # Explicit dtypes keep every leaf STRONG-typed: a weak-typed scalar
    # (e.g. jnp.asarray(1e-8)) becomes strong after the first update and
    # the jitted step would carry two cache entries per seed count.
    return {'qc': qc_params, 'wm': wm_params, 'opt': opt,
            'scale': jnp.ones((), jnp.float32),
            'ema': jnp.asarray(1e-8, jnp.float32)}


def init_stacked(seeds, obs_dim, action_dim, qc_cfg, wm_cfg, num_dyn):
    """ Stack per-seed states along a leading axis. seeds: list of ints;
        each seed's key is fold_in(seed) so the stream is a function of the
        seed number alone. """
    states = [init_seed(jax.random.fold_in(jax.random.PRNGKey(0), s),
                        obs_dim, action_dim, qc_cfg, wm_cfg, num_dyn)
              for s in seeds]
    return jax.tree.map(lambda *xs: jnp.stack(xs), *states)


# ------------------------------------------------------------ noise makers

def qc_noise(key, batch_size, chunk_dim):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    return {'target': jax.random.normal(k1, (batch_size, chunk_dim)),
            'bc_z0': jax.random.normal(k2, (batch_size, chunk_dim)),
            'bc_t': jax.random.uniform(k3, (batch_size, 1)),
            'distill_noise': jax.random.normal(k4, (batch_size, chunk_dim))}


def wm_noise(key, batch_size, action_dim, wm_cfg, chunk_len):
    H = chunk_len
    p = wm_cfg['dropout']
    num_q, mlp_dim = wm_cfg['num_q'], wm_cfg['mlp_dim']
    ks = jax.random.split(key, 6)
    masks = (jax.random.bernoulli(
        ks[2], 1.0 - p, (H, num_q, batch_size, mlp_dim))
        .astype(jnp.float32) / (1.0 - p))
    pi_mask = (jax.random.bernoulli(
        ks[5], 1.0 - p, (2, batch_size * (H + 1), mlp_dim))
        .astype(jnp.float32) / (1.0 - p))
    return {'td_eps': jax.random.normal(ks[0], (batch_size * H, action_dim)),
            'td_idx': jax.random.permutation(ks[1], num_q)[:2],
            'q_masks': masks,
            'pi_eps': jax.random.normal(
                ks[3], (batch_size * (H + 1), action_dim)),
            'pi_idx': jax.random.permutation(ks[4], num_q)[:2],
            'pi_mask': pi_mask}


# -------------------------------------------------------------- one update

def make_update_fns(qc_cfg, wm_cfg, track_novelty):
    """ Jitted, vmapped update steps. Each takes the stacked state, stacked
        batches (S, B, ...) and per-seed keys (S, 2). """
    gamma_h = qc_cfg['gamma'] ** qc_cfg['chunk_len']
    chunk_dim = qc_cfg['action_dim'] * qc_cfg['chunk_len']

    def qc_one(state, batch, key):
        noise = qc_noise(key, batch['obs'].shape[0], chunk_dim)
        target_q = jqc.critic_target_values(
            state['qc'], batch['next_obs'], batch['chunk_reward'],
            batch['chunk_mask'], gamma_h, noise['target'], qc_cfg['q_agg'])
        new_qc, new_opt, parts = jqc.qc_update(
            state['qc'], state['opt']['qc'], batch['obs'], batch['chunk'],
            target_q, batch['valid'], batch['obs'], batch['chunk'],
            batch['step_valid'], noise, qc_cfg)
        state = dict(state)
        state['qc'] = new_qc
        state['opt'] = dict(state['opt'])
        state['opt']['qc'] = new_opt
        return state, parts

    def wm_one(state, batch, key):
        noise = wm_noise(key, batch['obs'].shape[0], qc_cfg['action_dim'],
                         wm_cfg, wm_cfg['chunk_len'])
        new_wm, new_opt, new_scale, new_ema, parts = jwm.wm_update(
            state['wm'], state['opt']['wm'], state['scale'], state['ema'],
            batch, noise, wm_cfg, track_novelty=track_novelty)
        state = dict(state)
        state['wm'] = new_wm
        state['opt'] = dict(state['opt'])
        state['opt']['wm'] = new_opt
        state['scale'] = new_scale
        state['ema'] = new_ema
        return state, parts

    return (jax.jit(jax.vmap(qc_one)), jax.jit(jax.vmap(wm_one)))


def make_qc_bestofn_update_fn(qc_cfg, return_next_chunk=False):
    """ The --arm=qc update (official QC, actor_type 'best-of-n'): same
        jit/vmap shape as make_update_fns' qc step, but the TD target's
        next action is the best of chunk.qc_num_samples BC-flow samples at
        s' (jqc.bestofn_target_values) and the losses are critic + BC flow
        only (jqc.qc_bestofn_update). No world-model step exists for this
        arm. Noise layout: target candidates (B, N, chunk_dim) plus the
        BC flow pair -- drawn from the same per-(seed, step) key the
        control arm's maker uses, split for this arm's own shapes.
        return_next_chunk also hands the target's next chunk back in parts
        (the novelty critic trains on it). """
    gamma_h = qc_cfg['gamma'] ** qc_cfg['chunk_len']
    chunk_dim = qc_cfg['action_dim'] * qc_cfg['chunk_len']
    n = int(qc_cfg['n_samples'])

    def noise_maker(key, batch_size):
        k1, k2, k3 = jax.random.split(key, 3)
        return {'target_cands': jax.random.normal(
                    k1, (batch_size, n, chunk_dim)),
                'bc_z0': jax.random.normal(k2, (batch_size, chunk_dim)),
                'bc_t': jax.random.uniform(k3, (batch_size, 1))}

    def qc_one(state, batch, key):
        noise = noise_maker(key, batch['obs'].shape[0])
        next_chunk = jqc.bestofn_next_actions(
            state['qc'], batch['next_obs'], noise['target_cands'],
            qc_cfg['flow_steps'], qc_cfg['q_agg'])
        target_q = jqc.chunk_target_values(
            state['qc'], batch['next_obs'], batch['chunk_reward'],
            batch['chunk_mask'], gamma_h, next_chunk, qc_cfg['q_agg'])
        new_qc, new_opt, parts = jqc.qc_bestofn_update(
            state['qc'], state['opt']['qc'], batch['obs'], batch['chunk'],
            target_q, batch['valid'], batch['obs'], batch['chunk'],
            batch['step_valid'], noise, qc_cfg)
        if return_next_chunk:
            parts['next_chunk'] = next_chunk
        state = dict(state)
        state['qc'] = new_qc
        state['opt'] = dict(state['opt'])
        state['opt']['qc'] = new_opt
        return state, parts

    return jax.jit(jax.vmap(qc_one))


def init_background_actor_opt(stacked):
    """ arm qc_sqc: a fresh Adam state for the one-step actor. The shared
        actor Adam has already counted the offline steps with zero gradients
        for this net, so using it here would skip Adam's early-step
        correction and make the first updates several times too large. """
    one = stacked['qc']['actor_onestep_flow']
    return {**stacked, 'onestep_opt': jax.vmap(optim.adam_init)(one)}


def make_background_actor_fn(qc_cfg):
    """ arm qc_sqc before the switch: SQC's one-step actor trains on the
        side with exactly its SQC loss (alpha * distillation - critic value)
        against the current QC flow and critic. Only actor_onestep_flow and
        its own Adam state change, so QC's training is untouched. Called
        before the QC update, i.e. on pre-update parameters, as in the joint
        SQC update. """
    chunk_dim = qc_cfg['action_dim'] * qc_cfg['chunk_len']

    def one(state, batch, key):
        noise = jax.random.normal(key, (batch['obs'].shape[0], chunk_dim))

        def loss_fn(actor):
            distill, q_loss = jqc.onestep_actor_losses(
                {**state['qc'], 'actor_onestep_flow': actor}, batch['obs'],
                noise, qc_cfg)
            return qc_cfg['alpha'] * distill + q_loss, {
                'onestep_distill_loss': distill, 'onestep_q': -q_loss}

        actor = state['qc']['actor_onestep_flow']
        grads, parts = jax.grad(loss_fn, has_aux=True)(actor)
        actor, opt = optim.adam_step(actor, grads, state['onestep_opt'],
                                     qc_cfg['lr'])
        return {**state, 'qc': {**state['qc'], 'actor_onestep_flow': actor},
                'onestep_opt': opt}, parts

    return jax.jit(jax.vmap(one))


def switch_to_sqc(stacked):
    """ arm qc_sqc at the switch: the background actor's Adam averages move
        into the shared actor Adam that the SQC update uses. Networks, critic
        and every other optimizer state carry on as they are. """
    state = dict(stacked)
    one = state.pop('onestep_opt')
    actor = state['opt']['qc']['actor']
    merged = {'step': actor['step'],
              **{k: {**actor[k], 'actor_onestep_flow': one[k]}
                 for k in ('m', 'v')}}
    state['opt'] = {**state['opt'],
                    'qc': {**state['opt']['qc'], 'actor': merged}}
    return state


def make_select_fn(qc_cfg, sel_cfg):
    """ Jitted, vmapped decision: per seed, n candidates from the one-step
        actor at the seed's state, critic best-of-n plus (explore arm,
        collecting) the novelty bonus. Takes states (S, obs), keys (S, 2),
        emas (S,), gates (S,); returns per seed (selected index, the
        critic-only index, the selected chunk, the mean bonus). The
        critic-only index is the attribution counterfactual: the pick
        changed exactly when they differ. The fifth output is a dict of
        per-decision diagnostics (sigma_q always; the novelty fields are
        NaN on the no-bonus path) -- log-only, nothing feeds back. """
    n = sel_cfg['n_candidates']
    chunk_dim = qc_cfg['action_dim'] * qc_cfg['chunk_len']
    AUX_KEYS = ('sigma_q', 'd_mean', 'ratio_mean', 'nu_mean', 'nu_max',
                'nu_frac_active', 'nu_frac_saturated')

    def one(qc_params, wm_params, state, key, ema, g, w, collecting, nov):
        cand_noise = jax.random.normal(key, (n, chunk_dim))
        if sel_cfg.get('candidate_source', 'actor') == 'bc':
            # --arm=qc: candidates are BC-flow samples (the official
            # best-of-n policy, acfql.py:180-196), not one-step actor
            # samples. Python-level branch: the 'actor' arms trace the
            # exact code they always did.
            cands, qs, critic_score = js.score_candidates_bc(
                qc_params, state, cand_noise, qc_cfg['q_agg'],
                qc_cfg['flow_steps'])
        else:
            cands, qs, critic_score = js.score_candidates(
                qc_params, state, cand_noise, qc_cfg['q_agg'])
        crit_idx = jnp.argmax(critic_score)
        if sel_cfg['beta'] > 0.0 and collecting:
            feat_n = jnp.broadcast_to(state.reshape(1, -1),
                                      (n, state.shape[-1]))
            if sel_cfg.get('novelty_mode', 'ref_ratio') == 'disagreement':
                score, bonus, _, aux = js.disagreement_bonus(
                    wm_params, feat_n, cands, critic_score, w, g,
                    qc_cfg['chunk_len'], qc_cfg['action_dim'])
                if nov is not None:
                    # Long lookahead (jax_engine/novelty.py): bonus =
                    # g * w * ratio * (d + d0 * F).
                    bonus = nov['ratio'] * (
                        bonus + g * w * nov['d0'] * jnov.future(
                            nov['critic'], feat_n, cands))
                    score = critic_score + bonus
            else:
                score, bonus, _, aux = js.explore_bonus(
                    wm_params, feat_n, cands, qs, critic_score, ema, g,
                    sel_cfg['beta'], sel_cfg['nu_cap'],
                    qc_cfg['chunk_len'], qc_cfg['action_dim'])
            idx = jnp.argmax(score)
            bonus_mean = bonus.mean()
        else:
            idx = crit_idx
            bonus_mean = jnp.zeros(())
            aux = {k: (critic_score.std() if k == 'sigma_q'
                       else jnp.full((), jnp.nan)) for k in AUX_KEYS}
        # The ema THIS decision actually consumed (the log must not read
        # it from anywhere else: run_online's `stacked` binding goes stale
        # after the first update; decide()'s closure does not).
        aux['d_ref'] = ema
        return idx, crit_idx, cands[idx], bonus_mean, aux

    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0, 0, 0, 0, 0, None, 0)),
                   static_argnums=7)


# ------------------------------------------------------------- checkpoints

def save_checkpoint(path, stacked, extra):
    """ Everything a branch needs: stacked params/opt/scale/ema plus host
        state (numpy replay generators, bandit pulls, jax key, step
        counters) in `extra`. The dataset is NOT saved -- it reloads from
        the official npz. """
    host = jax.tree.map(np.asarray, stacked)
    with open(path, 'wb') as f:
        pickle.dump({'stacked': host, 'extra': extra}, f)


def load_checkpoint(path):
    with open(path, 'rb') as f:
        blob = pickle.load(f)
    return (jax.tree.map(jnp.asarray, blob['stacked']), blob['extra'])

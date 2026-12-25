""" The long-lookahead novelty bonus (wm_explore.novelty_horizon_steps > 0,
    --arm=qc_explore only). The 5-step bonus scores a candidate chunk by its
    own world-model disagreement d. This adds a learned critic F for the
    novelty that comes AFTER the chunk:

        novelty(s, chunk) = d(s, chunk) / d0 + F(s, chunk)
        F target          = discount * (d(s', chunk') / d0 + F_target(s', chunk'))

    chunk' is the chunk QC's own TD target picks at s' (best of N by the task
    critic). discount = 1 - chunk_len / horizon_steps per chunk, so the
    average lookahead is horizon_steps env steps. d is recomputed with the
    CURRENT world model on every batch, so novelty fades once it is learned.
    The target is not cut at a terminal state: cutting it would make solving
    the task look like a loss of novelty.

    F never touches the reward, the task critic, the policy or eval. It has
    the task critic's architecture, optimizer and target rate. """

import jax
import jax.numpy as jnp

from jax_engine import nets as jn
from jax_engine import optim
from jax_engine import qc as jqc
from jax_engine import wm as jwm


def init(key, obs_dim, qc_cfg):
    dim = obs_dim + qc_cfg['action_dim'] * qc_cfg['chunk_len']
    critic = {'members': [
        jn.qc_mlp_init(k, dim, qc_cfg['hidden_dim'], qc_cfg['num_layers'], 1,
                       layer_norm=True)
        for k in jax.random.split(key, qc_cfg['ensemble'])]}
    return {'critic': critic, 'target': jax.tree.map(lambda x: x, critic),
            'opt': optim.adam_init(critic)}


def disagreement(wm_params, obs, chunk, qc_cfg):
    acts = chunk.reshape(obs.shape[0], qc_cfg['chunk_len'],
                         qc_cfg['action_dim'])
    return jwm.path_disagreement(wm_params, jn.encode(wm_params, obs), acts)


def update(nov, wm_params, batch, next_chunk, d0, discount, qc_cfg):
    d_next = disagreement(wm_params, batch['next_obs'], next_chunk, qc_cfg)
    boot = jn.critic_apply(nov['target'], batch['next_obs'],
                           next_chunk).mean(0)
    target = jax.lax.stop_gradient(
        discount * (d_next[:, None] / d0 + boot))

    def loss_fn(p):
        f = jn.critic_apply(p, batch['obs'], batch['chunk'])
        return (batch['valid'] * (f - target[None]) ** 2).mean(), f.mean()

    (loss, f_mean), grads = jax.value_and_grad(loss_fn, has_aux=True)(
        nov['critic'])
    critic, opt = optim.adam_step(nov['critic'], grads, nov['opt'],
                                  qc_cfg['lr'])
    tau = qc_cfg['critic_target_tau']
    tgt = jax.tree.map(lambda t, p: (1.0 - tau) * t + tau * p,
                       nov['target'], nov['critic'])
    return ({'critic': critic, 'target': tgt, 'opt': opt},
            {'loss': loss, 'future_mean': f_mean,
             'target_mean': target.mean(), 'd_ratio': (d_next / d0).mean()})


def make_update_fn(discount, qc_cfg):
    """ One F update per seed on the batch and next chunk the QC update just
        used. """
    def one(nov, wm_params, batch, next_chunk, d0):
        return update(nov, wm_params, batch, next_chunk, d0, discount, qc_cfg)
    return jax.jit(jax.vmap(one))


def make_next_chunk_fn(qc_cfg):
    """ QC's next chunk at s', for the pretraining phase (online, the QC
        update hands its own over). """
    n = int(qc_cfg['n_samples'])
    dim = qc_cfg['action_dim'] * qc_cfg['chunk_len']

    def one(qc_params, next_obs, key):
        return jqc.bestofn_next_actions(
            qc_params, next_obs,
            jax.random.normal(key, (next_obs.shape[0], n, dim)),
            qc_cfg['flow_steps'], qc_cfg['q_agg'])
    return jax.jit(jax.vmap(one))


def future(critic, feat_n, cands):
    return jn.critic_apply(critic, feat_n, cands).mean(0).squeeze(-1)


def spread_stats(nov, wm_params, state, cands, d0, qc_cfg):
    """ One state's candidate statistics for the bonus scale: the spread of
        the 5-step novelty and of the full novelty, whether the two heads of
        F rank the candidates alike, and whether the most novel candidate
        changes. """
    feat_n = jnp.broadcast_to(state.reshape(1, -1),
                              (cands.shape[0], state.shape[-1]))
    d = disagreement(wm_params, feat_n, cands, qc_cfg) / d0
    heads = jn.critic_apply(nov['critic'], feat_n, cands).squeeze(-1)
    full = d + heads.mean(0)
    c = heads - heads.mean(1, keepdims=True)
    corr = (c[0] * c[1]).sum() / jnp.sqrt(
        (c[0] ** 2).sum() * (c[1] ** 2).sum() + 1e-20)
    return {'sd_near': d.std(), 'sd_full': full.std(),
            'sd_future': heads.mean(0).std(), 'head_corr': corr,
            'pick_differs': (jnp.argmax(d) != jnp.argmax(full)).astype(
                jnp.float32)}

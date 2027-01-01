""" The world-model exploration bonus.

    While collecting online data, each candidate chunk gets

        score = critic's score + w * disagreement

    The disagreement is how much the world model's dynamics heads differ about
    the states along the chunk's imagined path (the signal of Disagreement,
    Pathak et al. 2019, and Plan2Explore, Sekar et al. 2020). It is only used
    to pick which chunk to play: rewards, critic and policy never see it, and
    evaluation is always without it.

    w = beta * (spread of the critic's scores) / (mean disagreement), both
    measured once per seed, when online training starts, on 4096 states of the
    offline data. It never changes afterwards, so the bonus fades exactly as
    fast as the world model learns what the agent visits. """

import jax
import jax.numpy as jnp
import numpy as np

from common import nets as jn
from common import world_model

STATES, GROUP = 4096, 256

# --bonus=...: 'on' is the method, the others are its controls.
#   shuffled  the same bonuses, dealt out to the wrong chunks
#   random    a random other chunk, as often as the bonus would change the pick
#   critics   DF-ExpEnse's score (arXiv 2606.19656, eq. 2) instead: lowest
#             critic + 0.5 * spread of the critics, over the same chunks and one
#             from the offline policy. Meant for --qc.ensemble=10.
MODES = ('off', 'on', 'shuffled', 'random', 'critics')
NEEDS_WEIGHT = ('on', 'shuffled', 'random')


def disagreement(wm_params, obs, cands, chunk_len, action_dim):
    """ One state, its candidate chunks (N, D) -> (N,). """
    n = cands.shape[0]
    o = jnp.broadcast_to(obs.reshape(1, -1), (n, obs.shape[-1]))
    return world_model.path_disagreement(
        wm_params, jn.encode(wm_params, o),
        cands.reshape(n, chunk_len, action_dim))


def pick(mode, score, d, w, rate, key):
    """ Which chunk to play, with what is logged about it. rate: how often
        'random' leaves the critic's choice. """
    best = jnp.argmax(score)
    k1, k2 = jax.random.split(key)
    if mode == 'shuffled':
        d = jax.random.permutation(k1, d)
    choice = jnp.argmax(score + w * d)
    aux = {'bonus': (w * d).mean(), 'disagreement': d.mean()}
    if mode == 'random':
        aux['wanted'] = choice != best
        n = score.shape[0]
        other = (best + jax.random.randint(k1, (), 1, n)) % n
        choice = jnp.where(jax.random.uniform(k2) < rate, other, best)
    return choice, {'changed': choice != best, **aux}


def pick_by_critics(critic, obs, cands, score, extra):
    """ extra: one chunk (1, D) of the offline policy. """
    c = jnp.concatenate([cands, extra])
    o = jnp.broadcast_to(obs.reshape(1, -1), (c.shape[0], obs.shape[-1]))
    qs = jn.critic_apply(critic, o, c).squeeze(-1)
    spread = qs.std(0)
    choice = jnp.argmax(qs.min(0) + 0.5 * spread)
    return c[choice], {'changed': choice != jnp.argmax(score),
                       'bonus': (0.5 * spread).mean(),
                       'disagreement': spread.mean()}


def calibrate(propose, state, replay, seeds, beta, cfg, make_key):
    """ The weight w of every seed, with what it was computed from. """
    def one(agent, wm, obs, key):
        c, score = propose(agent, obs, key, cfg)
        d = disagreement(wm, obs, c, cfg['chunk_len'], cfg['action_dim'])
        return d.mean(), score.std()

    f = jax.jit(jax.vmap(jax.vmap(one, in_axes=(None, None, 0, 0))))
    # generators and keys of its own, so nothing else is disturbed
    rows = np.stack([np.random.default_rng(2_000_000_033 + s).integers(
        0, replay.offline_size, STATES) for s in seeds])
    d0, sigma = np.zeros(len(seeds)), np.zeros(len(seeds))
    for j in range(0, STATES, GROUP):
        idx = rows[:, j:j + GROUP]
        obs = jnp.stack([replay.shared['obs'][i] for i in idx])
        keys = jnp.stack([jnp.stack([make_key(11, (s, j + k))
                                     for k in range(GROUP)]) for s in seeds])
        d, q = f(state['qc'], state['wm'], obs, keys)
        d0 += np.asarray(d, np.float64).sum(1)
        sigma += np.asarray(q, np.float64).sum(1)
    d0 = (d0 / STATES).astype(np.float32)
    sigma = (sigma / STATES).astype(np.float32)
    if not (np.isfinite(d0).all() and (d0 > 0).all()
            and np.isfinite(sigma).all()):
        raise ValueError(f'bonus calibration failed: d0 {d0}, sigma {sigma}')
    return {'w': (beta * sigma / d0).astype(np.float32), 'd0': d0,
            'sigma_Q0': sigma}

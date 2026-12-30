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


def disagreement(wm_params, obs, cands, chunk_len, action_dim):
    """ One state, its candidate chunks (N, D) -> (N,). """
    n = cands.shape[0]
    o = jnp.broadcast_to(obs.reshape(1, -1), (n, obs.shape[-1]))
    return world_model.path_disagreement(
        wm_params, jn.encode(wm_params, o),
        cands.reshape(n, chunk_len, action_dim))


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

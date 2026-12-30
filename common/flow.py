""" What the policies and critics of all three methods share: the behaviour
    flow (a policy that copies the data), its loss, and the optimizer step. """

import jax
import jax.numpy as jnp

from common import nets as jn
from common import optim

sg = jax.lax.stop_gradient


def agg(qs, how):
    """ One value from the critic ensemble (axis 0). """
    return qs.min(0) if how == 'min' else qs.mean(0)


def flow_actions(flow, obs, noise, flow_steps):
    """ Chunks from the behaviour flow: noise -> flow_steps Euler steps, one
        clip at the end. """
    chunk = noise
    for i in range(flow_steps):
        t = jnp.full((chunk.shape[0], 1), i / flow_steps, dtype=chunk.dtype)
        chunk = chunk + jn.actor_vf_apply(flow, obs, chunk, t) / flow_steps
    return jnp.clip(chunk, -1.0, 1.0)


def bc_flow_loss(flow, obs, chunk, step_valid, z0, t, chunk_len, action_dim):
    """ Straight-line velocity regression; steps past an episode's end are
        masked, then a plain mean over all elements. """
    x_t = (1.0 - t) * z0 + t * chunk
    vel = chunk - z0
    pred = jn.actor_vf_apply(flow, obs, x_t, t)
    sq = (pred - vel) ** 2
    sq = sq.reshape(-1, chunk_len, action_dim) * step_valid[..., None]
    return sq.mean()


def adam_and_target(params, opt, grads, groups, lr, tau):
    """ One Adam step for each group of networks, then the slow copy of the
        critic. groups: {optimizer name: names of its networks}. """
    new, new_opt = dict(params), {}
    for name, nets in groups.items():
        p, new_opt[name] = optim.adam_step(
            {k: params[k] for k in nets}, {k: grads[k] for k in nets},
            opt[name], lr)
        new.update(p)
    # Official QC and DQC both move the target towards the critic from BEFORE
    # this step.
    new['critic_target'] = jax.tree.map(
        lambda tp, p: (1.0 - tau) * tp + tau * p,
        params['critic_target'], params['critic'])
    return new, new_opt


def init_opt(params, groups):
    return {name: optim.adam_init({k: params[k] for k in nets})
            for name, nets in groups.items()}

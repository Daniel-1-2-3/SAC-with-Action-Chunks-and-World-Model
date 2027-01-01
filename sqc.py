""" SQC, with or without the exploration bonus.

    Training is official QC-FQL (github.com/ColinQiyangLi/qc, agents/acfql.py
    with actor_type 'distill-ddpg'): a flow that copies the data, a one-step
    actor kept close to that flow (alpha) while raising the critic's value,
    and a chunked critic. To act, 16 chunks are drawn from the one-step actor
    and the critic picks one.

        python sqc.py --bonus=off --seeds=0,1,2 [--load=offline.ckpt] [...]

    --bonus=on adds the world-model bonus (common/bonus.py) to the critic's
    scores while collecting online data. --target=imagined extends the critic's
    target by one imagined chunk (common/chunk_model.py) online. """

import jax
import jax.numpy as jnp

import qc
from common import nets as jn
from common import train
from common.flow import (adam_and_target, agg, bc_flow_loss, flow_actions,
                         init_opt, sg)

NAME = 'sqc'
LOADS = ('sqc', 'control', 'explore_v1')
USES_GOALS = False
GROUPS = {'actor': ('actor_bc_flow', 'actor_onestep_flow'),
          'critic': ('critic',)}
sample = qc.sample


def settings(config, obs_dim, action_dim, goal):
    return {**qc.settings(config, obs_dim, action_dim, goal),
            'alpha': float(config.qc.alpha),
            'n_candidates': int(config.qc.select_n)}


def init(key, cfg):
    _, kb, _ = jax.random.split(key, 3)
    params, _ = qc.init(key, cfg)
    params['actor_onestep_flow'] = jn.qc_mlp_init(
        kb, cfg['obs_dim'] + cfg['chunk_dim'], cfg['hidden_dim'],
        cfg['num_layers'], cfg['chunk_dim'], layer_norm=False)
    return params, init_opt(params, GROUPS)


def update(params, opt, batch, key, cfg):
    B, D = batch['obs'].shape[0], cfg['chunk_dim']
    k1, k2, k3, k4 = jax.random.split(key, 4)
    target_noise = jax.random.normal(k1, (B, D))
    z0 = jax.random.normal(k2, (B, D))
    t = jax.random.uniform(k3, (B, 1))
    actor_noise = jax.random.normal(k4, (B, D))
    obs, next_obs = batch['obs'], batch['next_obs']

    # Critic target: reward + gamma^h * target critic at the actor's chunk.
    nxt = jnp.clip(jn.actor_vf_apply(params['actor_onestep_flow'], next_obs,
                                     target_noise), -1.0, 1.0)
    boot = agg(jn.critic_apply(params['critic_target'], next_obs, nxt),
               cfg['q_agg'])
    target = (batch['chunk_reward'] + cfg['gamma'] ** cfg['chunk_len']
              * batch['chunk_mask'] * boot)

    def loss_fn(p):
        qs = jn.critic_apply(p['critic'], obs, batch['chunk'])
        critic_loss = (batch['valid'] * (qs - target[None]) ** 2).mean()
        bc = bc_flow_loss(p['actor_bc_flow'], obs, batch['chunk'],
                          batch['step_valid'], z0, t, cfg['chunk_len'],
                          cfg['action_dim'])
        # The one-step actor: stay close to the flow, raise the critic.
        copy = sg(flow_actions(p['actor_bc_flow'], obs, actor_noise,
                               cfg['flow_steps']))
        a = jn.actor_vf_apply(p['actor_onestep_flow'], obs, actor_noise)
        distill = ((a - copy) ** 2).mean()
        q = agg(jn.critic_apply(sg(p['critic']), obs,
                                jnp.clip(a, -1.0, 1.0)), cfg['q_agg'])
        actor_loss = bc + cfg['alpha'] * distill + -q.mean()
        return critic_loss + actor_loss, {
            'critic_loss': critic_loss, 'actor_loss': actor_loss,
            'bc_flow_loss': bc, 'distill_loss': distill,
            'critic_q': qs.mean(0).mean(), 'critic_target_q': target.mean()}

    trainable = {k: params[k] for nets in GROUPS.values() for k in nets}
    grads, parts = jax.grad(loss_fn, has_aux=True)(trainable)
    params, opt = adam_and_target(params, opt, grads, GROUPS, cfg['lr'],
                                  cfg['tau'])
    return params, opt, parts


def next_chunk(params, obs, key, cfg):
    """ The policy's chunk at a batch of states, as in the critic's target. """
    noise = jax.random.normal(key, (obs.shape[0], cfg['chunk_dim']))
    return jnp.clip(jn.actor_vf_apply(params['actor_onestep_flow'], obs,
                                      noise), -1.0, 1.0)


def propose(params, obs, key, cfg):
    """ One state -> candidate chunks (N, D) and the critic's scores (N,). """
    n = cfg['n_candidates']
    noise = jax.random.normal(key, (n, cfg['chunk_dim']))
    o = jnp.broadcast_to(obs.reshape(1, -1), (n, obs.shape[-1]))
    c = jnp.clip(jn.actor_vf_apply(params['actor_onestep_flow'], o, noise),
                 -1.0, 1.0)
    q = agg(jn.critic_apply(params['critic'], o, c), cfg['q_agg'])
    return c, q.squeeze(-1)


if __name__ == '__main__':
    import sys
    train.main(sys.modules[__name__])

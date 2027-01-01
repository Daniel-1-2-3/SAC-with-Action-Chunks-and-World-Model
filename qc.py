""" QC, with or without the exploration bonus.

    Official QC (github.com/ColinQiyangLi/qc, agents/acfql.py with actor_type
    'best-of-n'): the policy is a flow that copies the data; to act, 32 chunks
    are drawn from it and the critic picks one. The critic learns with the
    same best-of-32 choice at the next state.

        python qc.py --bonus=off --seeds=0,1,2 [--load=offline.ckpt] [...]

    --bonus=on adds the world-model bonus (common/bonus.py) to the critic's
    scores while collecting online data. --target=imagined extends the critic's
    target by one imagined chunk (common/chunk_model.py) online. """

import jax
import jax.numpy as jnp

from common import nets as jn
from common import train
from common.flow import (adam_and_target, agg, bc_flow_loss, flow_actions,
                         init_opt)

NAME = 'qc'
LOADS = ('qc', 'qc_wm')     # offline checkpoints this method can start from
USES_GOALS = False
GROUPS = {'actor': ('actor_bc_flow',), 'critic': ('critic',)}


def settings(config, obs_dim, action_dim, goal):
    c = config.qc
    return {'gamma': float(c.gamma), 'chunk_len': int(c.chunk_len),
            'action_dim': action_dim, 'chunk_dim': action_dim * c.chunk_len,
            'obs_dim': obs_dim, 'batch_size': int(c.batch_size),
            'lr': float(c.lr), 'tau': float(c.critic_target_tau),
            'hidden_dim': int(c.hidden_dim), 'num_layers': int(c.num_layers),
            'ensemble': int(c.ensemble), 'q_agg': str(c.q_agg),
            'flow_steps': int(c.flow_steps),
            'n_candidates': int(c.qc_num_samples)}


def init(key, cfg):
    ka, _, kc = jax.random.split(key, 3)
    O, D = cfg['obs_dim'], cfg['chunk_dim']
    mlp = lambda k, i, o, ln: jn.qc_mlp_init(
        k, i, cfg['hidden_dim'], cfg['num_layers'], o, layer_norm=ln)
    params = {
        'actor_bc_flow': mlp(ka, O + D + 1, D, False),
        'critic': {'members': [mlp(k, O + D, 1, True)
                               for k in jax.random.split(kc,
                                                         cfg['ensemble'])]}}
    params['critic_target'] = params['critic']
    return params, init_opt(params, GROUPS)


def sample(replay, gens, cfg):
    return replay.gather_chunks(replay.starts(
        cfg['batch_size'], cfg['chunk_len'], gens), cfg['gamma'])


def best_of_n(params, obs, noise, cfg):
    """ noise (B, N, D) -> the N chunks (B, N, D) and their scores (B, N). """
    B, N, D = noise.shape
    o = jnp.repeat(obs, N, axis=0)
    c = flow_actions(params['actor_bc_flow'], o, noise.reshape(B * N, D),
                     cfg['flow_steps'])
    q = agg(jn.critic_apply(params['critic'], o, c), cfg['q_agg'])
    return c.reshape(B, N, D), q.reshape(B, N)


def update(params, opt, batch, key, cfg):
    B, D = batch['obs'].shape[0], cfg['chunk_dim']
    k1, k2, k3 = jax.random.split(key, 3)
    cand_noise = jax.random.normal(k1, (B, cfg['n_candidates'], D))
    z0 = jax.random.normal(k2, (B, D))
    t = jax.random.uniform(k3, (B, 1))

    # Critic target: reward + gamma^h * target critic at the chosen chunk.
    c, q = best_of_n(params, batch['next_obs'], cand_noise, cfg)
    nxt = c[jnp.arange(B), jnp.argmax(q, axis=-1)]
    boot = agg(jn.critic_apply(params['critic_target'], batch['next_obs'],
                               nxt), cfg['q_agg'])
    target = (batch['chunk_reward'] + cfg['gamma'] ** cfg['chunk_len']
              * batch['chunk_mask'] * boot)

    def loss_fn(p):
        qs = jn.critic_apply(p['critic'], batch['obs'], batch['chunk'])
        critic_loss = (batch['valid'][None] * (qs - target[None]) ** 2).mean()
        bc = bc_flow_loss(p['actor_bc_flow'], batch['obs'], batch['chunk'],
                          batch['step_valid'], z0, t, cfg['chunk_len'],
                          cfg['action_dim'])
        return critic_loss + bc, {
            'critic_loss': critic_loss, 'bc_flow_loss': bc,
            'critic_q': qs.mean(0).mean(), 'critic_target_q': target.mean()}

    trainable = {k: params[k] for nets in GROUPS.values() for k in nets}
    grads, parts = jax.grad(loss_fn, has_aux=True)(trainable)
    params, opt = adam_and_target(params, opt, grads, GROUPS, cfg['lr'],
                                  cfg['tau'])
    return params, opt, parts


def next_chunk(params, obs, key, cfg):
    """ The policy's chunk at a batch of states, as in the critic's target. """
    B = obs.shape[0]
    noise = jax.random.normal(key, (B, cfg['n_candidates'], cfg['chunk_dim']))
    c, q = best_of_n(params, obs, noise, cfg)
    return c[jnp.arange(B), jnp.argmax(q, axis=-1)]


def propose(params, obs, key, cfg):
    """ One state -> candidate chunks (N, D) and the critic's scores (N,). """
    noise = jax.random.normal(key, (cfg['n_candidates'], cfg['chunk_dim']))
    c, q = best_of_n(params, obs.reshape(1, -1), noise[None], cfg)
    return c[0], q[0]


if __name__ == '__main__':
    import sys
    train.main(sys.modules[__name__])

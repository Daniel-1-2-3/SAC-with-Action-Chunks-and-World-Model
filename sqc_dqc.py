""" SQC with DQC's goal-conditioned critic, with or without the bonus.

    The policy is SQC's (sqc.py). Only the critic is replaced, by the one of
    Decoupled Q-chunking (arXiv 2512.10926, github.com/ColinQiyangLi/dqc,
    agents/dqc.py). It is told a goal and learns how soon that goal is
    reached: value = gamma^(steps to go), 1 at the goal. Any state that was
    really visited can serve as the goal of the steps before it, so every
    episode teaches it, whatever the task. Its parts:

        chunk critic    judges 25-step chunks, so values travel 25 steps
                        per update
        critic          judges the 5-step chunks the policy produces, learned
                        from the chunk critic (expectile kappa_d)
        value           the state alone, a high quantile (kappa_b) of the
                        critic over what the data does there

    A goal is the benchmark's own goal format (OGBench "oracle
    representation"; for the cube tasks the positions of all cubes). The
    policy is trained for the same kind of relabelled goals, and acting uses
    the task's goal.

        python sqc_dqc.py --bonus=off --seeds=0,1,2 [--load=offline.ckpt]

    --bonus=on adds the world-model bonus (common/bonus.py) to the critic's
    scores while collecting online data. Training is identical either way. """

import jax
import jax.numpy as jnp
import numpy as np

import sqc
from common import nets as jn
from common import train
from common.flow import (adam_and_target, bc_flow_loss, flow_actions,
                         init_opt, sg)

NAME = 'sqc_dqc'
LOADS = ('sqc_dqc',)
USES_GOALS = True
GROUPS = {'actor': ('actor_bc_flow', 'actor_onestep_flow'),
          'critic': ('critic', 'chunk_critic', 'value')}


def settings(config, obs_dim, action_dim, goal):
    d = config.dqc
    return {**sqc.settings(config, obs_dim, action_dim, goal),
            'goal': np.asarray(goal, np.float32), 'goal_dim': len(goal),
            'gamma': float(d.gamma), 'q_agg': str(d.q_agg),
            'critic_batch': int(d.batch_size),
            'critic_hidden': int(d.hidden_dim),
            'critic_layers': int(d.num_layers),
            'critic_chunk': int(d.critic_chunk),
            'kappa_b': float(d.kappa_b), 'kappa_d': float(d.kappa_d),
            'p_cur': float(d.p_current_goal), 'p_traj': float(d.p_future_goal)}


def init(key, cfg, critic_outputs=1):
    k_flow, k_actor, k_c, k_h, k_v = jax.random.split(key, 5)
    O, G, D = cfg['obs_dim'], cfg['goal_dim'], cfg['chunk_dim']
    H = cfg['critic_chunk'] * cfg['action_dim']
    act = lambda k, i: jn.qc_mlp_init(k, i, cfg['hidden_dim'],
                                      cfg['num_layers'], D, layer_norm=False)
    val = lambda k, i: jn.qc_mlp_init(
        k, i, cfg['critic_hidden'], cfg['critic_layers'], critic_outputs,
        layer_norm=True)
    pair = lambda k, i: {'members': [val(x, i) for x in jax.random.split(
        k, cfg['ensemble'])]}
    params = {'actor_bc_flow': act(k_flow, O + D + 1),
              'actor_onestep_flow': act(k_actor, O + G + D),
              'critic': pair(k_c, O + G + D),
              'chunk_critic': pair(k_h, O + G + H),
              'value': val(k_v, O + G)}
    params['critic_target'] = params['critic']
    return params, init_opt(params, GROUPS)


# ------------------------------------------------------- hindsight sampling

def draw_goals(rng, rows, n, need, cfg):
    """ n (start, goal) pairs for one seed. need: real steps a start must
        still have ahead of it. The goal is the start itself (p_cur), a later
        state of the same episode, uniformly (p_traj), or any state (rest).
        Returns start slots, goal slots, and the steps from start to goal (a
        large number where the goal is not on the start's path). """
    def starts():
        slot = rng.integers(0, rows.size, n)
        left = rows.steps_left(slot)
        while (bad := left < need).any():
            slot[bad] = rng.integers(0, rows.size, bad.sum())
            left[bad] = rows.steps_left(slot[bad])
        return slot, left

    slot, left = starts()
    u = rng.random(n)
    later = np.round(1 * u + left * (1 - u)).astype(np.int64)
    other, _ = starts()
    traj = rng.random(n) < cfg['p_traj'] / (1.0 - cfg['p_cur'])
    ahead = np.where(rng.random(n) < cfg['p_cur'], 0,
                     np.where(traj, later, NEVER))
    return slot, other, ahead


NEVER = 1 << 20


def sample(replay, gens, cfg):
    """ critic: DQC's batch, 25 real steps per row. actor: SQC's batch, 5 real
        steps per row, with goals drawn the same way. """
    out = {}
    for name, n, need in (('critic', cfg['critic_batch'],
                           cfg['critic_chunk']),
                          ('actor', cfg['batch_size'], cfg['chunk_len'])):
        d = [draw_goals(g, replay.rows(i), n, need, cfg)
             for i, g in enumerate(gens)]
        slot, other, ahead = (np.stack(x) for x in zip(*d))
        out[name] = replay.gather_goal_chunks(slot, other, ahead, need, NEVER)
    return out


# ----------------------------------------------------------------- learning

def bce(logit, target):
    return -(jax.nn.log_sigmoid(logit) * target
             + jax.nn.log_sigmoid(-logit) * (1.0 - target))


def pair_logits(p, obs, goal, chunk):
    return jn.critic_apply(p, jnp.concatenate([obs, goal], -1),
                           chunk)[..., 0]


def value_logit(p, obs, goal):
    return jn.qc_mlp_apply(p, jnp.concatenate([obs, goal], -1))[..., 0]


def logit_of(prob):
    prob = jnp.clip(prob, 1e-6, 1.0 - 1e-6)
    return jnp.log(prob) - jnp.log(1.0 - prob)


def agg_logits(logits, how):
    """ The ensemble's min or mean probability, as a logit. """
    return logits.min(0) if how == 'min' else logit_of(
        jax.nn.sigmoid(logits).mean(0))


def in_reward_units(logit, cfg):
    """ gamma^(steps to go) as the return of a -1-per-step reward that stops
        at the goal, which is what SQC's own critic learns: the two differ
        only by this formula. It keeps alpha's meaning. """
    return -jax.nn.sigmoid(-logit) / (1.0 - cfg['gamma'])


def critic_losses(p, params, b, cfg):
    """ DQC's three losses. p: the networks being trained; params: the same
        networks before this step, for everything that is a target. """
    g, h, D = cfg['gamma'], cfg['critic_chunk'], cfg['chunk_dim']
    obs, goal, long = b['obs'], b['goal'], b['chunk']
    short = long[:, :D]

    # The goal reached within the chunk: gamma^(steps to it). Else the value
    # of the state after the chunk.
    ahead = b['ahead']
    hit = ahead < h
    nxt = jax.nn.sigmoid(value_logit(params['value'], b['next_obs'], goal))
    y = sg(jnp.where(hit, g ** jnp.minimum(ahead, h), g ** h * nxt))
    long_logit = pair_logits(p['chunk_critic'], obs, goal, long)
    chunk_loss = bce(long_logit, y).mean()

    # The 5-step critic follows the 25-step one, optimistically.
    y = sg(jax.nn.sigmoid(pair_logits(params['chunk_critic'], obs, goal,
                                      long)))
    logit = pair_logits(p['critic'], obs, goal, short)
    w = jnp.where(y >= jax.nn.sigmoid(logit), cfg['kappa_d'],
                  1.0 - cfg['kappa_d'])
    critic_loss = (sg(w) * bce(logit, y)).mean()

    # The value is a high quantile of the 5-step critic over the data.
    y = sg(agg_logits(pair_logits(params['critic_target'], obs, goal, short),
                      cfg['q_agg']))
    v = value_logit(p['value'], obs, goal)
    w = jnp.where(y >= v, cfg['kappa_b'], 1.0 - cfg['kappa_b'])
    value_loss = (sg(w) * jnp.abs(v - y)).mean()
    return chunk_loss + critic_loss + value_loss, {
        'chunk_critic_loss': chunk_loss, 'critic_loss': critic_loss,
        'value_loss': value_loss, 'critic_q': jax.nn.sigmoid(logit).mean(),
        'value': jax.nn.sigmoid(v).mean()}


def actor_losses(p, params, b, key, cfg):
    """ SQC's policy losses; the one-step actor also sees the goal. """
    B, D = b['obs'].shape[0], cfg['chunk_dim']
    k1, k2, k3 = jax.random.split(key, 3)
    z0 = jax.random.normal(k1, (B, D))
    t = jax.random.uniform(k2, (B, 1))
    noise = jax.random.normal(k3, (B, D))
    obs, goal = b['obs'], b['goal']
    bc = bc_flow_loss(p['actor_bc_flow'], obs, b['chunk'],
                      jnp.ones((B, cfg['chunk_len'])), z0, t,
                      cfg['chunk_len'], cfg['action_dim'])
    copy = sg(flow_actions(p['actor_bc_flow'], obs, noise,
                           cfg['flow_steps']))
    a = jn.actor_vf_apply(p['actor_onestep_flow'],
                          jnp.concatenate([obs, goal], -1), noise)
    distill = ((a - copy) ** 2).mean()
    q = in_reward_units(agg_logits(pair_logits(
        sg(params['critic']), obs, goal, jnp.clip(a, -1.0, 1.0)),
        cfg['q_agg']), cfg)
    loss = bc + cfg['alpha'] * distill - q.mean()
    return loss, {'actor_loss': loss, 'bc_flow_loss': bc,
                  'distill_loss': distill, 'actor_q': q.mean()}


def update(params, opt, batch, key, cfg):
    def loss_fn(p):
        lc, a = critic_losses(p, params, batch['critic'], cfg)
        la, b = actor_losses(p, params, batch['actor'], key, cfg)
        return lc + la, {**a, **b}

    trainable = {k: params[k] for nets in GROUPS.values() for k in nets}
    grads, parts = jax.grad(loss_fn, has_aux=True)(trainable)
    params, opt = adam_and_target(params, opt, grads, GROUPS, cfg['lr'],
                                  cfg['tau'])
    return params, opt, parts


def propose(params, obs, key, cfg):
    """ One state -> candidate chunks (N, D) and the critic's scores (N,),
        for the task's goal. """
    n = cfg['n_candidates']
    noise = jax.random.normal(key, (n, cfg['chunk_dim']))
    o = jnp.broadcast_to(obs.reshape(1, -1), (n, obs.shape[-1]))
    goal = jnp.broadcast_to(jnp.asarray(cfg['goal']), (n, cfg['goal_dim']))
    c = jnp.clip(jn.actor_vf_apply(params['actor_onestep_flow'],
                                   jnp.concatenate([o, goal], -1), noise),
                 -1.0, 1.0)
    q = agg_logits(pair_logits(params['critic'], o, goal, c), cfg['q_agg'])
    return c, in_reward_units(q, cfg)


if __name__ == '__main__':
    import sys
    train.main(sys.modules[__name__])

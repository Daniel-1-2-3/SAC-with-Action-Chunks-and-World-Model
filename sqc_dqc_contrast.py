""" sqc_dqc.py with one addition to the critic: it also learns to tell which
    goal the data really reached.

    DQC's rule teaches how far a goal is, but only very slowly which goal the
    arm is heading for. So each critic network gets a second output, trained
    on contrastive RL's question (Eysenbach et al. 2022): is this goal one
    that was reached soon after this state (and chunk), or not? The wrong
    goals come half from the same episode, the hard cases (in-trajectory
    negatives, Ziarko et al. 2025), and half from anywhere.

    DQC's own losses are unchanged, and its output is still the only one that
    is used, to pick chunks and to train the policy. The second output only
    shapes what the networks look at.

        python sqc_dqc_contrast.py --bonus=off --seeds=0,1,2 [--load=...] """

import jax
import jax.numpy as jnp
import numpy as np

import sqc_dqc as dqc
from common import nets as jn
from common import train
from common.flow import adam_and_target

NAME = 'sqc_dqc_contrast'
LOADS = (NAME,)
USES_GOALS = True
GROUPS = dqc.GROUPS
propose = dqc.propose


def settings(config, obs_dim, action_dim, goal):
    return {**dqc.settings(config, obs_dim, action_dim, goal),
            'near': float(config.contrast.near),
            'same_episode': float(config.contrast.same_episode)}


def init(key, cfg):
    return dqc.init(key, cfg, critic_outputs=2)


def sample(replay, gens, cfg):
    """ dqc's batches, and for the critic's rows one goal really reached a few
        steps later (right) and one other goal (wrong). """
    n, need = cfg['critic_batch'], cfg['critic_chunk']
    out = dqc.sample(replay, gens, cfg)
    slots, ahead, other = [], [], []
    for i, rng in enumerate(gens):
        rows = replay.rows(i)
        slot, anywhere, _ = dqc.draw_goals(rng, rows, n, need, cfg)
        left, before = rows.steps_left(slot), rows.steps_before(slot)
        slots.append(slot)
        ahead.append(np.minimum(rng.geometric(1.0 - cfg['near'], n), left))
        same = (slot + rng.integers(-before, left)) % replay.capacity
        other.append(np.where(rng.random(n) < cfg['same_episode'], same,
                              anywhere))
    slots, ahead, other = (np.stack(x) for x in (slots, ahead, other))
    right = replay.gather_goal_chunks(slots, slots, ahead, need, dqc.NEVER)
    wrong = replay.gather_goal_chunks(
        slots, other, np.full_like(ahead, dqc.NEVER), 1, dqc.NEVER)
    out['contrast'] = {'obs': right['obs'], 'chunk': right['chunk'],
                       'right': right['goal'], 'wrong': wrong['goal']}
    return out


def contrast_loss(p, b, cfg):
    def two(net, goal, chunk=None):
        x = jnp.concatenate([b['obs'], goal], -1)
        return (jn.qc_mlp_apply(net, x) if chunk is None
                else jn.critic_apply(net, x, chunk))[..., 1]
    loss = 0.0
    for net, chunk in (('critic', b['chunk'][:, :cfg['chunk_dim']]),
                       ('chunk_critic', b['chunk']), ('value', None)):
        loss = (loss + dqc.bce(two(p[net], b['right'], chunk), 1.0).mean()
                + dqc.bce(two(p[net], b['wrong'], chunk), 0.0).mean())
    return loss


def update(params, opt, batch, key, cfg):
    def loss_fn(p):
        lc, a = dqc.critic_losses(p, params, batch['critic'], cfg)
        la, b = dqc.actor_losses(p, params, batch['actor'], key, cfg)
        con = contrast_loss(p, batch['contrast'], cfg)
        return lc + la + con, {**a, **b, 'contrast_loss': con}

    trainable = {k: params[k] for nets in GROUPS.values() for k in nets}
    grads, parts = jax.grad(loss_fn, has_aux=True)(trainable)
    params, opt = adam_and_target(params, opt, grads, GROUPS, cfg['lr'],
                                  cfg['tau'])
    return params, opt, parts


if __name__ == '__main__':
    import sys
    train.main(sys.modules[__name__])

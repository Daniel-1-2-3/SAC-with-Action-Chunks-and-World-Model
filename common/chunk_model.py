""" The one-chunk target (--target=imagined).

    While training online, the critic's target is extended past the real chunk
    by one imagined chunk:

        target = real chunk reward
                 + discount^5 * episode goes on * (imagined reward of the next
                     chunk + discount^5 * imagined episode goes on
                     * target critic at the imagined state after it)

    The next chunk is the one the policy picks at the REAL next state. Its
    outcome comes from a small model trained on the same batches as the critic:
    state and chunk -> state after the chunk, reward over the chunk, whether
    the episode goes on. Nothing imagined is ever stored, and the policy's own
    losses never see it.

    The model starts online training already fitted to the offline data, with
    random numbers of its own, so every arm can start from one offline
    checkpoint. """

import jax
import jax.numpy as jnp

from common import nets as jn
from common import optim


def settings(config):
    c = config.chunk_model
    return {'members': int(c.members), 'hidden_dim': int(c.hidden_dim),
            'num_layers': int(c.num_layers), 'lr': float(c.lr),
            'imagined_chunks': int(c.imagined_chunks)}


def init(key, scale, cfg, m):
    """ scale: the usual size of each state entry's change over a chunk. """
    nets = [jn.qc_mlp_init(k, cfg['obs_dim'] + cfg['chunk_dim'],
                           m['hidden_dim'], m['num_layers'],
                           cfg['obs_dim'] + 2, layer_norm=True)
            for k in jax.random.split(key, m['members'])]
    return {'nets': nets, 'scale': scale, 'opt': optim.adam_init(nets)}


def change_scale(obs, next_obs, valid):
    """ (N, obs_dim) twice, (N, 1) -> (obs_dim,). """
    w = valid / valid.sum()
    d = next_obs - obs
    mean = (w * d).sum(0)
    return jnp.maximum(jnp.sqrt((w * (d - mean) ** 2).sum(0)), 0.01)


def predict(model, obs, chunk):
    """ State after the chunk, its reward (B, 1), whether the episode goes on
        (B, 1). """
    y = jnp.stack([jn.actor_vf_apply(n, obs, chunk)
                   for n in model['nets']]).mean(0)
    O = obs.shape[-1]
    return (obs + model['scale'] * y[:, :O], y[:, O:O + 1],
            jax.nn.sigmoid(y[:, O + 1:]))


def update(model, batch, m):
    O = batch['obs'].shape[-1]
    change = (batch['next_obs'] - batch['obs']) / model['scale']
    goes_on = batch['chunk_mask']

    def loss_fn(nets):
        y = jnp.stack([jn.actor_vf_apply(n, batch['obs'], batch['chunk'])
                       for n in nets])
        logit = y[..., O + 1:]
        parts = {
            'state_loss': ((y[..., :O] - change) ** 2).mean(-1, keepdims=True),
            'reward_loss': (y[..., O:O + 1] - batch['chunk_reward']) ** 2,
            'goes_on_loss': jax.nn.softplus(logit) - goes_on * logit}
        parts = {k: (batch['valid'] * v).mean((1, 2)).sum()
                 for k, v in parts.items()}
        return sum(parts.values()), parts

    grads, parts = jax.grad(loss_fn, has_aux=True)(model['nets'])
    nets, opt = optim.adam_step(model['nets'], grads, model['opt'], m['lr'])
    return {**model, 'nets': nets, 'opt': opt}, parts


def extend(model, next_chunk, batch, key, cfg, m):
    """ The batch with its reward, mask and next state moved on by the imagined
        chunks. next_chunk(obs, key) is the policy's choice. """
    far = cfg['gamma'] ** cfg['chunk_len']
    obs, reward, mask = (batch['next_obs'], batch['chunk_reward'],
                         batch['chunk_mask'])
    for i in range(m['imagined_chunks']):
        chunk = next_chunk(obs, jax.random.fold_in(key, i))
        obs, r, goes_on = predict(model, obs, chunk)
        reward = reward + far * mask * r
        mask = far * mask * goes_on
    return {**batch, 'next_obs': obs, 'chunk_reward': reward,
            'chunk_mask': mask}

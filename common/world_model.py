""" The world model: TD-MPC2's latent model (state inputs), with several
    dynamics heads. Every method trains it the same way next to the policy and
    critic, on its own losses, and it never changes them. It has one use: the
    exploration bonus (bonus.py) reads how much the dynamics heads disagree
    about where a candidate chunk leads (path_disagreement).

    Random inputs come in as explicit arrays (make_noise). """

import jax
import jax.numpy as jnp

from common import nets as jn
from common import optim

sg = jax.lax.stop_gradient


def running_scale_update(value, x, tau):
    """ EMA of the clamped 5th-95th percentile
        span; non-finite spans leave the value unchanged. """
    x = sg(x).flatten().astype(jnp.float32)
    lo = jnp.quantile(x, 0.05)
    hi = jnp.quantile(x, 0.95)
    span = jnp.maximum(hi - lo, 1.0)
    new = (1 - tau) * value + tau * span
    return jnp.where(jnp.isfinite(span), new, value)


def td_target(params, next_obs, reward, mask, gamma, td_eps, td_idx,
              action_dim):
    """ reward + gamma * mask * min over two random
        TARGET heads at a sampled prior action, whole (B, H) batch in one
        pass. Returns ((B, H, 1) targets, (B, H, latent) next latents). """
    B, H = reward.shape[:2]
    next_z = jn.encode(params, next_obs)
    flat_z = next_z.reshape(B * H, -1)
    a = jn.pi(params, flat_z, td_eps, action_dim)[1]
    q = jn.q_subset(params, flat_z, a, td_idx, reduce='min', target=True)
    return reward + gamma * mask * q.reshape(B, H, 1), next_z


def losses(params, obs0, next_z_real, action, reward, valid, td_targets,
           q_masks, cfg):
    """ Consistency + reward + value on one latent
        rollout through the dynamics-ensemble mean, rho-discounted per step,
        each term divided by horizon. Returns (total, parts, zs). """
    horizon = action.shape[1]
    z = jn.encode(params, obs0)
    zs = [z]
    consistency_loss = 0.0
    reward_loss = 0.0
    value_loss = 0.0
    rho = 1.0
    for t in range(horizon):
        w = valid[:, t]
        reward_loss = reward_loss + rho * (w * jn.soft_ce(
            jn.reward_logits(params, z, action[:, t]), reward[:, t],
            cfg['vmin'], cfg['vmax'], cfg['num_bins'])).mean()
        q_logits = jn.q_logits(params, z, action[:, t],
                               dropout_mask=q_masks[t])
        value_loss = value_loss + rho * (w * jn.soft_ce(
            q_logits, td_targets[:, t], cfg['vmin'], cfg['vmax'],
            cfg['num_bins'])).mean()
        preds = jn.next_all(params, z, action[:, t])
        consistency_loss = consistency_loss + rho * (
            w * ((preds - next_z_real[:, t]) ** 2).mean(-1, keepdims=True)
        ).mean()
        z = preds.mean(0)
        zs.append(z)
        rho *= cfg['rho']
    consistency_loss = consistency_loss / horizon
    reward_loss = reward_loss / horizon
    value_loss = value_loss / horizon
    total = (cfg['consistency_coef'] * consistency_loss
             + cfg['reward_coef'] * reward_loss
             + cfg['value_coef'] * value_loss)
    parts = {'loss_consistency': consistency_loss,
             'loss_reward': reward_loss, 'loss_value': value_loss}
    return total, parts, jnp.stack(zs, axis=1)


def path_disagreement(params, z, actions):
    """ Roll the actions through the ensemble mean, reduce
        each step's per-dim head variance by mean(-1), then mean over steps.
        Returns (B,). Row-wise: row i depends only on z[i], actions[i]. """
    steps = []
    for k in range(actions.shape[1]):
        preds = jn.next_all(params, z, actions[:, k])
        var = preds.var(0)          # ddof 0 == torch unbiased=False
        steps.append(var.mean(-1, keepdims=True))
        z = preds.mean(0)
    return jnp.stack(steps, 0).mean(0).squeeze(-1)


def pi_loss_and_scale(params, zs, valid_z, scale, pi_eps, pi_idx, pi_mask,
                      cfg, action_dim):
    """ The policy prior's loss. Gradients reach pi_net only. Returns (pi_loss, new_scale, parts).
    """
    B, T = zs.shape[:2]
    flat = zs.reshape(B * T, -1)
    _, a, _log_prob, scaled_entropy = jn.pi(params, flat, pi_eps,
                                            action_dim)
    q_params = {**params, 'Qs': sg(params['Qs'])}
    q = jn.q_subset(q_params, flat, a, pi_idx, reduce='avg',
                    dropout_mask=pi_mask)
    q = q.reshape(B, T, 1)
    scaled_entropy = scaled_entropy.reshape(B, T, 1)
    new_scale = running_scale_update(scale, q[:, 0], cfg['tau'])
    q = q / new_scale
    rho = jnp.asarray([cfg['rho'] ** t for t in range(T)], dtype=zs.dtype)
    per_step = -(cfg['entropy_coef'] * scaled_entropy + q) * valid_z
    pi_loss = (per_step.mean(axis=(0, 2)) * rho).mean()
    return pi_loss, new_scale, {'loss_pi': pi_loss}


MAIN_TRAINABLE = ('encoder', 'dynamics', 'reward', 'Qs')


def update(params, opt, scale, batch, noise, cfg):
    """ One step: TD target -> joint losses -> clip and Adam (encoder at
        lr * enc_lr_scale) -> prior update (its own Adam) -> target update.
        batch: obs/next_obs/action (B,H,...), reward/mask/valid (B,H,1).
        Returns (params, opt, scale, metrics). """
    action_dim = batch['action'].shape[-1]
    td_targets, next_z_real = td_target(
        params, batch['next_obs'], batch['reward'], batch['mask'],
        cfg['gamma'], noise['td_eps'], noise['td_idx'], action_dim)
    td_targets = sg(td_targets)
    next_z_real = sg(next_z_real)

    trainable = {k: params[k] for k in MAIN_TRAINABLE}

    def loss_fn(tp):
        p = {**params, **tp}
        total, parts, zs = losses(p, batch['obs'][:, 0], next_z_real,
                                  batch['action'], batch['reward'],
                                  batch['valid'], td_targets,
                                  noise['q_masks'], cfg)
        return total, (parts, zs)

    (total, (parts, zs)), grads = jax.value_and_grad(
        loss_fn, has_aux=True)(trainable)
    parts = dict(parts)
    parts['loss_total'] = total
    parts['td_target_mean'] = td_targets.mean()

    grads, grad_norm = optim.clip_by_global_norm(grads, cfg['grad_clip_norm'])
    parts['grad_norm'] = grad_norm
    # The encoder learns at lr * enc_lr_scale.
    enc_new, opt_enc = optim.adam_step(
        trainable['encoder'], grads['encoder'], opt['main_enc'],
        cfg['lr'] * cfg['enc_lr_scale'])
    rest = {k: trainable[k] for k in ('dynamics', 'reward', 'Qs')}
    rest_g = {k: grads[k] for k in ('dynamics', 'reward', 'Qs')}
    rest_new, opt_rest = optim.adam_step(rest, rest_g, opt['main_rest'],
                                         cfg['lr'])
    new_params = {**params, 'encoder': enc_new, **rest_new}

    # Prior update on detached latents: valid_z prepends a column of
    # ones (latent 0 is always inside the episode).
    zs = sg(zs)
    valid_z = jnp.concatenate([jnp.ones_like(batch['valid'][:, :1]),
                               batch['valid']], axis=1)

    def pi_fn(pi_net):
        p = {**new_params, 'pi_net': pi_net}
        loss, new_scale, pparts = pi_loss_and_scale(
            p, zs, valid_z, scale, noise['pi_eps'], noise['pi_idx'],
            noise['pi_mask'], cfg, action_dim)
        return loss, (new_scale, pparts)

    pi_grads, (new_scale, pparts) = jax.grad(pi_fn, has_aux=True)(
        new_params['pi_net'])
    pi_grads, pi_norm = optim.clip_by_global_norm(pi_grads,
                                                  cfg['grad_clip_norm'])
    parts.update(pparts)
    parts['pi_grad_norm'] = pi_norm
    pi_new, opt_pi = optim.adam_step(new_params['pi_net'], pi_grads,
                                     opt['pi'], cfg['lr'], eps=1e-5)
    new_params['pi_net'] = pi_new

    # tp <- (1-tau) tp + tau p.
    tau = cfg['tau']
    new_params['Qs_target'] = jax.tree.map(
        lambda tp, p: tp * (1 - tau) + p * tau,
        new_params['Qs_target'], new_params['Qs'])

    new_opt = {'main_enc': opt_enc, 'main_rest': opt_rest, 'pi': opt_pi}
    return new_params, new_opt, new_scale, parts


def init(key, obs_dim, action_dim, cfg):
    """ (params, opt) of one seed. """
    params = jn.tdmpc_nets_init(
        key, obs_dim, action_dim, latent_dim=512, mlp_dim=cfg['mlp_dim'],
        enc_dim=256, enc_layers=2, simnorm_dim=8, num_q=cfg['num_q'],
        num_bins=cfg['num_bins'], vmin=cfg['vmin'], vmax=cfg['vmax'],
        num_dyn=cfg['num_dyn'])
    return params, {
        'main_enc': optim.adam_init(params['encoder']),
        'main_rest': optim.adam_init(
            {k: params[k] for k in ('dynamics', 'reward', 'Qs')}),
        'pi': optim.adam_init(params['pi_net'])}


def make_noise(key, batch_size, action_dim, cfg):
    """ td_eps (B*H, A), td_idx (2,): the TD target's action draw and its two
        target heads; q_masks (H, num_q, B, mlp_dim): dropout; pi_eps, pi_idx,
        pi_mask: the same for the prior's update. """
    H, p = cfg['chunk_len'], cfg['dropout']
    num_q, mlp_dim = cfg['num_q'], cfg['mlp_dim']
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

""" The TD-MPC2 world-model update, ported from tdmpc/agent.py
    (q_mode 'step', the shared config; 'chunk' mode is not used by the kill
    test and is not ported -- asserted below).

    References: RunningScale :20-44, _td_target :272-283, update :285-356,
    reduce_disagreement :383-391 (novelty 'mean' only -- the model object
    always uses its default, see arms/wm_explore.py:57-68), path_disagreement
    :393-422 (rollout_chunks=1, the default the arm never overrides),
    update_novelty_reference :424-450 (ref_mode 'rollout'), _losses :452-492,
    _pi_loss :533-540, _update_pi :567-606, _soft_update_target :622-625,
    optimizer construction :110-126 (encoder at lr*enc_lr_scale, prior with
    its OWN Adam at eps 1e-5, one global grad clip over the main group).

    One difference in FORM, none in math: torch's update_novelty_reference
    gathers the windows that stay inside one episode with .nonzero() (a host
    sync); here the same mean is computed as a mask-weighted mean over all
    rows (path_disagreement is row-wise, so the kept rows' mean is
    identical), and the EMA is a carried device scalar.

    Stochastic inputs are explicit in `noise`:
        td_eps     (B*H, A)     the TD target's prior draw     (:281)
        td_idx     (2,)         its two random target heads    (:363)
        q_masks    (H, num_q, B, mlp_dim)  Q-head dropout masks, one per
                                rollout step's value term (model.py:205-206;
                                scaled 0/(1/keep) values, ones at eval)
        pi_eps     (B*(H+1), A) the prior-update draw          (:537)
        pi_idx     (2,)         its two random Q heads         (:539)
        pi_mask    (2, B*(H+1), mlp_dim)   dropout mask for that Q call
"""

import jax
import jax.numpy as jnp

from jax_engine import nets as jn
from jax_engine import optim

sg = jax.lax.stop_gradient


def running_scale_update(value, x, tau):
    """ RunningScale.update (:33-41): EMA of the clamped 5th-95th percentile
        span; non-finite spans leave the value unchanged. """
    x = sg(x).flatten().astype(jnp.float32)
    lo = jnp.quantile(x, 0.05)
    hi = jnp.quantile(x, 0.95)
    span = jnp.maximum(hi - lo, 1.0)
    new = (1 - tau) * value + tau * span
    return jnp.where(jnp.isfinite(span), new, value)


def td_target(params, next_obs, reward, mask, gamma, td_eps, td_idx,
              action_dim):
    """ _td_target (:272-283): reward + gamma * mask * min over two random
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
    """ _losses (:452-492): consistency + reward + value on one latent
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
    """ path_disagreement (:393-422) for novelty 'mean', novelty_at 'path',
        rollout_chunks 1: roll the actions through the ensemble mean, reduce
        each step's per-dim head variance by mean(-1), then mean over steps.
        Returns (B,). Row-wise: row i depends only on z[i], actions[i]. """
    steps = []
    for k in range(actions.shape[1]):
        preds = jn.next_all(params, z, actions[:, k])
        var = preds.var(0)          # ddof 0 == torch unbiased=False
        steps.append(var.mean(-1, keepdims=True))
        z = preds.mean(0)
    return jnp.stack(steps, 0).mean(0).squeeze(-1)


def update_novelty_reference(params, ema, zs, action, valid, chunk_len):
    """ update_novelty_reference (:424-450), ref_mode 'rollout': the same
        path measure over the first chunk_len REAL actions of every window
        that stays inside one episode; EMA 0.99/0.01, first real value
        replaces the 1e-8 init. Mask-weighted mean replaces torch's
        .nonzero() gather (identical value, no host sync). """
    T = min(chunk_len, action.shape[1])
    keep = (valid[:, :T, 0].min(axis=1) > 0.5).astype(jnp.float32)
    n_keep = keep.sum()
    d_all = path_disagreement(params, sg(zs[:, 0]), action[:, :T])
    d = (d_all * keep).sum() / jnp.maximum(n_keep, 1.0)
    new = jnp.where(ema > 1e-8, 0.99 * ema + 0.01 * d, d)
    return jnp.where(n_keep > 0, new, ema)


def pi_loss_and_scale(params, zs, valid_z, scale, pi_eps, pi_idx, pi_mask,
                      cfg, action_dim):
    """ _pi_loss (:533-540) + the scale/rho/masking of _update_pi
        (:594-600). Gradients reach pi_net only: the Q parameters are
        stop_gradiented (torch freezes requires_grad, :583-593) and zs are
        already detached by the caller. Returns (pi_loss, new_scale, parts).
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


def wm_update(params, opt, scale, novelty_ema, batch, noise, cfg,
              track_novelty=False):
    """ TDMPC2Model.update (:285-356) for q_mode 'step', one pure function:
        TD target -> joint losses -> (novelty EMA) -> clip + main Adam
        (encoder at lr*enc_lr_scale) -> prior update (own Adam, eps 1e-5)
        -> target soft-update. batch: obs/next_obs/action (B,H,...),
        reward/mask/valid (B,H,1). opt: {'main', 'pi'} adam states.
        Returns (params, opt, scale, novelty_ema, metrics). """
    assert cfg['q_mode'] == 'step', 'only the step q_mode is ported'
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

    new_ema = novelty_ema
    if track_novelty:
        new_ema = update_novelty_reference(params, novelty_ema, zs,
                                           batch['action'], batch['valid'],
                                           cfg['chunk_len'])

    grads, grad_norm = optim.clip_by_global_norm(grads, cfg['grad_clip_norm'])
    parts['grad_norm'] = grad_norm
    # Two torch param groups (encoder lr*enc_lr_scale, rest lr) over ONE
    # Adam: per-parameter, so two adam_step calls with different lrs match.
    enc_new, opt_enc = optim.adam_step(
        trainable['encoder'], grads['encoder'], opt['main_enc'],
        cfg['lr'] * cfg['enc_lr_scale'])
    rest = {k: trainable[k] for k in ('dynamics', 'reward', 'Qs')}
    rest_g = {k: grads[k] for k in ('dynamics', 'reward', 'Qs')}
    rest_new, opt_rest = optim.adam_step(rest, rest_g, opt['main_rest'],
                                         cfg['lr'])
    new_params = {**params, 'encoder': enc_new, **rest_new}

    # update_pi on detached latents (:333-335): valid_z prepends a column of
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

    # _soft_update_target (:622-625): tp <- (1-tau) tp + tau p.
    tau = cfg['tau']
    new_params['Qs_target'] = jax.tree.map(
        lambda tp, p: tp * (1 - tau) + p * tau,
        new_params['Qs_target'], new_params['Qs'])

    new_opt = {'main_enc': opt_enc, 'main_rest': opt_rest, 'pi': opt_pi}
    return new_params, new_opt, new_scale, new_ema, parts

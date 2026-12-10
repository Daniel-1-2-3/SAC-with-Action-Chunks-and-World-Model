""" QC-FQL losses and the joint update, ported from
    sac_chunked/sac_chunk_agent.py (ChunkAgent.update, :221-265;
    bc_flow_loss, :357-371; compute_flow_actions, :167-178;
    chunk_target_values, :193-198; update_target, :458-461) and the
    orchestration in sac_chunked/experiment.py (Arm.critic_target :128-133,
    agent_update :155-173).

    Every stochastic input is an EXPLICIT array in `noise`, so the
    equivalence harness can replay torch's draws and training can pass
    jax.random draws:
        bc_z0          (B, chunk_dim)  randn_like(bc_chunk)  (:361)
        bc_t           (B, 1)          rand                  (:362)
        distill_noise  (B, chunk_dim)  self.noise(B)         (:248)
        target_noise   (B, chunk_dim)  the TD target's sample_chunk draw
                                       (chunk_target_values :197)
"""

import jax
import jax.numpy as jnp

from jax_engine import nets as jn

sg = jax.lax.stop_gradient


def agg(qs, q_agg):
    """ ChunkAgent._agg (:156-157). """
    return qs.min(0) if q_agg == 'min' else qs.mean(0)


def flow_actions(bc_flow_p, feat, noises, flow_steps):
    """ compute_flow_actions (:167-178): Euler integration of the behavior
        flow, velocity divided by flow_steps, one clip at the end. """
    chunk = noises
    for i in range(flow_steps):
        t = jnp.full((chunk.shape[0], 1), i / flow_steps, dtype=chunk.dtype)
        chunk = chunk + jn.actor_vf_apply(bc_flow_p, feat, chunk,
                                          t) / flow_steps
    return jnp.clip(chunk, -1.0, 1.0)


def critic_target_values(params, next_feat, reward, mask, gamma_h,
                         target_noise, q_agg):
    """ Arm.critic_target (experiment.py:128-133) + chunk_target_values
        (:193-198): R + gamma^h * mask * agg(Q_target(s', one_step(s'))). """
    next_chunk = jnp.clip(
        jn.actor_vf_apply(params['actor_onestep_flow'], next_feat,
                          target_noise), -1.0, 1.0)
    boot = agg(jn.critic_apply(params['critic_target'], next_feat,
                               next_chunk), q_agg)
    return reward + gamma_h * mask * boot


def bc_flow_loss(bc_flow_p, bc_feat, bc_chunk, bc_valid, bc_z0, bc_t,
                 chunk_len, action_dim):
    """ bc_flow_loss (:357-371): straight-line velocity regression;
        bc_valid masks per position, then a PLAIN mean over all elements. """
    x_t = (1.0 - bc_t) * bc_z0 + bc_t * bc_chunk
    vel = bc_chunk - bc_z0
    pred = jn.actor_vf_apply(bc_flow_p, bc_feat, x_t, bc_t)
    sq = (pred - vel) ** 2
    if bc_valid is not None:
        sq = sq.reshape(-1, chunk_len, action_dim) * bc_valid[..., None]
    return sq.mean()


def qc_losses(params, feat, chunk, target_q, valid, bc_feat, bc_chunk,
              bc_valid, noise, cfg):
    """ The combined loss of ChunkAgent.update (:238-259), from one set of
        pre-update parameters. cfg: dict with alpha, flow_steps, q_agg,
        chunk_len, action_dim. Returns (total, parts). """
    qs = jn.critic_apply(params['critic'], feat, chunk)
    sq = (qs - sg(target_q)[None]) ** 2
    critic_loss = (valid * sq).mean()

    bc = bc_flow_loss(params['actor_bc_flow'], bc_feat, bc_chunk, bc_valid,
                      noise['bc_z0'], noise['bc_t'], cfg['chunk_len'],
                      cfg['action_dim'])
    # compute_flow_actions is @torch.no_grad in the reference (:166):
    # the distill target carries no gradient.
    target_flow_chunk = sg(flow_actions(params['actor_bc_flow'], feat,
                                        noise['distill_noise'],
                                        cfg['flow_steps']))
    actor_chunk = jn.actor_vf_apply(params['actor_onestep_flow'], feat,
                                    noise['distill_noise'])
    distill_loss = ((actor_chunk - target_flow_chunk) ** 2).mean()
    clipped = jnp.clip(actor_chunk, -1.0, 1.0)
    # Critic parameters frozen for the Q term (:253-257): gradient reaches
    # the one-step actor through the action input only.
    q = agg(jn.critic_apply(sg(params['critic']), feat, clipped),
            cfg['q_agg'])
    q_loss = -q.mean()
    actor_loss = bc + cfg['alpha'] * distill_loss + q_loss
    total = critic_loss + actor_loss
    return total, {'critic_loss': critic_loss, 'actor_loss': actor_loss,
                   'bc_flow_loss': bc, 'distill_loss': distill_loss,
                   'actor_q_term': q_loss,
                   'critic_q': qs.mean(0).mean(),
                   'critic_target_q': target_q.mean()}


TRAINABLE = ('actor_bc_flow', 'actor_onestep_flow', 'critic')


def qc_update(params, opt, feat, chunk, target_q, valid, bc_feat, bc_chunk,
              bc_valid, noise, cfg):
    """ ChunkAgent.update (:261-265) + update_target (:458-461): one
        combined backward, critic Adam over the critic, actor Adam over
        BOTH flow networks (one state, as the reference's single optimizer),
        then the polyak target update with critic_target_tau.

        opt: {'actor': adam_state, 'critic': adam_state}. Returns
        (new params, new opt, parts). """
    from jax_engine import optim

    trainable = {k: params[k] for k in TRAINABLE}

    def loss_fn(tp):
        p = dict(params)
        p.update(tp)
        return qc_losses(p, feat, chunk, target_q, valid, bc_feat, bc_chunk,
                         bc_valid, noise, cfg)

    grads, parts = jax.grad(loss_fn, has_aux=True)(trainable)

    actor_tree = {'actor_bc_flow': trainable['actor_bc_flow'],
                  'actor_onestep_flow': trainable['actor_onestep_flow']}
    actor_grads = {'actor_bc_flow': grads['actor_bc_flow'],
                   'actor_onestep_flow': grads['actor_onestep_flow']}
    new_actor, opt_actor = optim.adam_step(actor_tree, actor_grads,
                                           opt['actor'], cfg['lr'])
    new_critic, opt_critic = optim.adam_step(trainable['critic'],
                                             grads['critic'],
                                             opt['critic'], cfg['lr'])
    tau = cfg['critic_target_tau']
    new_target = jax.tree.map(lambda tp, p: (1.0 - tau) * tp + tau * p,
                              params['critic_target'], new_critic)
    new_params = dict(params)
    new_params.update(new_actor)
    new_params['critic'] = new_critic
    new_params['critic_target'] = new_target
    return new_params, {'actor': opt_actor, 'critic': opt_critic}, parts

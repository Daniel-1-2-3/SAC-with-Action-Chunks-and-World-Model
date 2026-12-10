""" E2: every loss's gradients, PyTorch reference vs JAX port, identical
    weights, identical batch, identical scripted noise. Pass condition
    (fixed by the brief): per-parameter gradient relative difference below
    1e-4; the worst tensor is reported.

    Losses covered: the QC combined loss's two halves (critic loss; actor
    loss = flow BC + alpha * distill + Q term) and the world-model joint
    loss (consistency + reward + value) plus the policy-prior loss.

    Run inside the JAX venv:
        /workspace/jax_venv/bin/python jax_engine/checks/e2_gradients.py
"""

import os
import pathlib
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import jax

jax.config.update('jax_default_matmul_precision', 'highest')

import numpy as np
import torch

import jax_engine.checks.harness as hz
from jax_engine import convert as cv
from jax_engine import qc as jqc
from jax_engine import wm as jwm

torch.set_float32_matmul_precision('highest')

B = 64
TOL = 1e-4


def tree_rel_rows(prefix, torch_tree, jax_tree, rows):
    """ Compare two same-structured pytrees per leaf tensor. """
    t_leaves, _t_def = jax.tree_util.tree_flatten_with_path(torch_tree)
    j_leaves = jax.tree_util.tree_leaves(jax_tree)
    assert len(t_leaves) == len(j_leaves)
    for (path, tv), jv in zip(t_leaves, j_leaves):
        name = prefix + jax.tree_util.keystr(path)
        hz.rel_diff(name, tv, jv, rows)


def qc_gradients(rows):
    agent = hz.build_torch_chunk_agent(seed=0)
    params = cv.from_chunk_agent(agent)
    cfg = hz.qc_cfg_dict()
    rng = np.random.default_rng(42)
    b = hz.make_qc_batch(rng, B)
    tt = {k: torch.from_numpy(v) for k, v in b.items()}
    gamma_h = cfg['gamma'] ** cfg['chunk_len']

    script = hz.ScriptedRNG(7)
    with hz.scripted_torch_rng(script):
        # Arm.critic_target (experiment.py:128-133)
        with torch.no_grad():
            target_q = tt['reward'] + gamma_h * tt['mask'] * \
                agent.chunk_target_values(tt['next_obs'])
        # the loss section of ChunkAgent.update (:238-259), pre-step
        qs = agent.critic(tt['obs'], tt['chunk'])
        sq = (qs - target_q.unsqueeze(0)) ** 2
        critic_loss = (tt['valid'] * sq).mean()
        bc = agent.bc_flow_loss(tt['obs'], tt['chunk'], tt['step_valid'])
        noises = agent.noise(B)
        target_flow = agent.compute_flow_actions(tt['obs'], noises)
        actor_chunk = agent.actor_onestep_flow(tt['obs'], noises)
        distill = ((actor_chunk - target_flow) ** 2).mean()
        clipped = torch.clamp(actor_chunk, -1.0, 1.0)
        for p in agent.critic.parameters():
            p.requires_grad_(False)
        q = agent._agg(agent.critic(tt['obs'], clipped))
        for p in agent.critic.parameters():
            p.requires_grad_(True)
        actor_loss = bc + agent.alpha * distill + (-q.mean())
        (critic_loss + actor_loss).backward()

    with cv.grads_mode():
        torch_grads = cv.from_chunk_agent(agent)
    torch_grads.pop('critic_target')

    # identical draws, in torch's consumption order
    tgt_noise = script.take('normal', (B, hz.CHUNK_LEN * hz.ACTION_DIM))
    noise = {'bc_z0': script.take('normal'), 'bc_t': script.take('uniform'),
             'distill_noise': script.take('normal')}
    assert not script.log

    jtarget = jqc.critic_target_values(params, b['next_obs'], b['reward'],
                                       b['mask'], gamma_h, tgt_noise,
                                       cfg['q_agg'])
    hz.rel_diff('qc/target_q', target_q.numpy(), jtarget, rows)

    trainable = {k: params[k] for k in jqc.TRAINABLE}

    def loss_fn(tp):
        p = {**params, **tp}
        total, _ = jqc.qc_losses(p, b['obs'], b['chunk'], jtarget,
                                 b['valid'], b['obs'], b['chunk'],
                                 b['step_valid'], noise, cfg)
        return total

    jax_grads = jax.grad(loss_fn)(trainable)
    for k in jqc.TRAINABLE:
        tree_rel_rows(f'qc/{k}', torch_grads[k], jax_grads[k], rows)


def wm_gradients(rows):
    model = hz.build_torch_tdmpc(seed=0)
    params = cv.from_tdmpc_nets(model.net)
    cfg = hz.wm_cfg_dict()
    rng = np.random.default_rng(43)
    b = hz.make_wm_batch(rng, B)
    tt = {k: torch.from_numpy(v) for k, v in b.items()}

    script = hz.ScriptedRNG(8)
    with hz.scripted_torch_rng(script):
        # update (:285-335) up to the two backwards, losses separated
        td_targets, next_z_real = model._td_target(tt['next_obs'],
                                                   tt['reward'], tt['mask'])
        model.net.train()
        total, _, _, _, zs = model._losses(tt['obs'][:, 0], next_z_real,
                                           tt['action'], tt['reward'],
                                           tt['valid'], td_targets)
        model.opt.zero_grad(set_to_none=True)
        total.backward()
        with cv.grads_mode():
            torch_main = cv.from_tdmpc_nets(model.net)

        # the prior loss exactly as _update_pi (:583-600) builds it
        for p in model._online_q_params:
            p.requires_grad_(False)
        zs_d = zs.detach()
        q, _, scaled_entropy = model._pi_loss(zs_d)
        for p in model._online_q_params:
            p.requires_grad_(True)
        model.scale.update(q[:, 0])
        qn = q / model.scale()
        valid_z = torch.cat([torch.ones_like(tt['valid'][:, :1]),
                             tt['valid']], dim=1)
        rho = torch.tensor([model.rho ** t for t in range(zs_d.shape[1])],
                           dtype=zs_d.dtype)
        per_step = -(model.cfg.entropy_coef * scaled_entropy + qn) * valid_z
        pi_loss = (per_step.mean(dim=(0, 2)) * rho).mean()
        model.pi_opt.zero_grad(set_to_none=True)
        pi_loss.backward()
        with cv.grads_mode():
            torch_pi = cv.from_tdmpc_mlp(model.net.pi_net)
        model.net.eval()

    H = hz.CHUNK_LEN
    noise = {
        'td_eps': script.take('normal', (B * H, hz.ACTION_DIM)),
        'td_idx': script.take('perm', (hz.wm_cfg_dict()['num_q'],))[:2],
        'q_masks': np.stack([script.take('dropout') for _ in range(H)]),
        # torch's _pi_loss draws eps on the UNFLATTENED (B, H+1, A) latents
        'pi_eps': script.take('normal', (B, H + 1, hz.ACTION_DIM))
        .reshape(B * (H + 1), hz.ACTION_DIM),
        'pi_idx': script.take('perm')[:2],
        'pi_mask': script.take('dropout'),
    }
    assert not script.log

    jtd, jnext_z = jwm.td_target(params, b['next_obs'], b['reward'],
                                 b['mask'], cfg['gamma'], noise['td_eps'],
                                 noise['td_idx'], hz.ACTION_DIM)
    hz.rel_diff('wm/td_targets', td_targets.detach().numpy(), jtd, rows)

    trainable = {k: params[k] for k in jwm.MAIN_TRAINABLE}

    def loss_fn(tp):
        p = {**params, **tp}
        total_j, _, zs_j = jwm.losses(p, b['obs'][:, 0], jnext_z,
                                      b['action'], b['reward'], b['valid'],
                                      jtd, noise['q_masks'], cfg)
        return total_j, zs_j

    jax_main, zs_j = jax.grad(loss_fn, has_aux=True)(trainable)
    hz.rel_diff('wm/zs_rollout', zs.detach().numpy(), zs_j, rows)
    for k in jwm.MAIN_TRAINABLE:
        tree_rel_rows(f'wm/{k}', torch_main[k], jax_main[k], rows)

    valid_z_j = np.concatenate([np.ones_like(b['valid'][:, :1]),
                                b['valid']], axis=1)

    def pi_fn(pi_net):
        p = {**params, 'pi_net': pi_net}
        loss, _, _ = jwm.pi_loss_and_scale(
            p, jax.lax.stop_gradient(zs_j), valid_z_j, 1.0,
            noise['pi_eps'], noise['pi_idx'], noise['pi_mask'], cfg,
            hz.ACTION_DIM)
        return loss

    jax_pi = jax.grad(pi_fn)(params['pi_net'])
    tree_rel_rows('wm/pi_net', torch_pi, jax_pi, rows)


def main():
    print('jax devices:', jax.devices())
    print('torch cuda available:', torch.cuda.is_available())
    assert not torch.cuda.is_available()
    rows = []
    qc_gradients(rows)
    wm_gradients(rows)
    worst = hz.print_rows(
        f'E2 gradient equivalence (batch {B}, scripted noise):', rows, TOL)
    if worst[3] < TOL:
        print(f'E2 PASSED: every tensor below {TOL} relative')
        return 0
    print(f'E2 FAILED: {worst[0]} at {worst[3]:.4g} >= {TOL}')
    return 1


if __name__ == '__main__':
    sys.exit(main())

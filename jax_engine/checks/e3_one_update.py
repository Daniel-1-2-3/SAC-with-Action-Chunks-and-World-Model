""" E3: one full update from identical weights, batch and noise -- the
    reference's optimizer steps against the JAX port's. Pass condition
    (fixed by the brief): every parameter matches to relative 1e-5 after
    the step.

    Daniel's ruling (2026-12-10): E3 passes via the float64 run (same code
    path, bound untouched). The float32 run is kept as context, and a
    RESTRICTED float32 comparison -- only elements whose torch gradient
    satisfies |g| > 1e-6, where Adam's first step is insensitive to float32
    noise -- is reported as supporting evidence. In float32 mode this
    script's verdict is the restricted comparison; in float64 mode it is
    the full one.

    QC side: Arm.critic_target + ChunkAgent.update + update_target
    (experiment.py:155-173). WM side: TDMPC2Model.update with the novelty
    reference on (the explore arm's configuration); the running scale and
    the novelty EMA are compared too.

    Run inside the JAX venv:
        /workspace/jax_venv/bin/python jax_engine/checks/e3_one_update.py
"""

import os
import pathlib
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import jax

jax.config.update('jax_default_matmul_precision', 'highest')
# Evidence mode for Daniel's E3 ruling: E3_DTYPE=float64 runs the SAME
# check in double precision on both sides, removing float32 reduction
# noise so Adam's first-step g/(|g|+eps) has nothing spurious to amplify.
DTYPE = os.environ.get('E3_DTYPE', 'float32')
if DTYPE == 'float64':
    jax.config.update('jax_enable_x64', True)

import numpy as np
import torch

import jax_engine.checks.harness as hz

NP_DTYPE = __import__('numpy').float64 if DTYPE == 'float64' else \
    __import__('numpy').float32
from jax_engine import convert as cv
from jax_engine import optim
from jax_engine import qc as jqc
from jax_engine import wm as jwm

torch.set_float32_matmul_precision('highest')

B = 64
TOL = 1e-5


def tree_rows(prefix, torch_tree, jax_tree, rows):
    t_leaves, _ = jax.tree_util.tree_flatten_with_path(torch_tree)
    j_leaves = jax.tree_util.tree_leaves(jax_tree)
    assert len(t_leaves) == len(j_leaves), prefix
    for (path, tv), jv in zip(t_leaves, j_leaves):
        hz.rel_diff(prefix + jax.tree_util.keystr(path), tv, jv, rows)


THRESHOLDS = (1e-6, 1e-5, 1e-4)


def masked_tree_rows(prefix, torch_tree, jax_tree, grad_tree, rows_by_t):
    """ Like tree_rows, but compares only elements where the TORCH gradient
        has |g| above a threshold (the restricted float32 evidence of
        Daniel's E3 ruling; 1e-6 is the ruled threshold, the others show
        where Adam's first-step eps-term sensitivity dies off). The scale
        stays the full tensor's max |value|. """
    t_leaves, _ = jax.tree_util.tree_flatten_with_path(torch_tree)
    j_leaves = jax.tree_util.tree_leaves(jax_tree)
    g_leaves = jax.tree_util.tree_leaves(grad_tree)
    assert len(t_leaves) == len(j_leaves) == len(g_leaves), prefix
    for (path, tv), jv, gv in zip(t_leaves, j_leaves, g_leaves):
        a = np.asarray(tv, dtype=np.float64)
        b = np.asarray(jv, dtype=np.float64)
        g = np.asarray(gv, dtype=np.float64)
        scale = max(float(np.abs(a).max()), 1e-8)
        for thresh in THRESHOLDS:
            m = np.abs(g) > thresh
            if not m.any():
                continue
            diff = float(np.abs(a[m] - b[m]).max())
            rows_by_t[thresh].append(
                (prefix + jax.tree_util.keystr(path), scale, diff,
                 diff / scale))


def qc_step(rows, rows_r):
    agent = hz.build_torch_chunk_agent(seed=0)
    if DTYPE == 'float64':
        for net in (agent.actor_bc_flow, agent.actor_onestep_flow,
                    agent.critic, agent.critic_target):
            net.double()
    params = cv.from_chunk_agent(agent)
    cfg = hz.qc_cfg_dict()
    rng = np.random.default_rng(42)
    b = hz.make_qc_batch(rng, B, dtype=NP_DTYPE)
    tt = {k: torch.from_numpy(v) for k, v in b.items()}
    gamma_h = cfg['gamma'] ** cfg['chunk_len']

    captured = {}
    orig_step = agent.critic_opt.step

    def step_hook(*a, **k):
        # Both losses have been backwarded when the critic steps: capture
        # every gradient for the restricted comparison.
        with cv.grads_mode():
            captured['g'] = cv.from_chunk_agent(agent)
        return orig_step(*a, **k)
    agent.critic_opt.step = step_hook

    script = hz.ScriptedRNG(7, dtype=NP_DTYPE)
    with hz.scripted_torch_rng(script):
        with torch.no_grad():
            target_q = tt['reward'] + gamma_h * tt['mask'] * \
                agent.chunk_target_values(tt['next_obs'])
        agent.update(tt['obs'], tt['chunk'], target_q, tt['valid'],
                     bc_feat=tt['obs'], bc_chunk=tt['chunk'],
                     bc_valid=tt['step_valid'], metrics_on=False)
        agent.update_target()
    agent.critic_opt.step = orig_step

    tgt_noise = script.take('normal')
    noise = {'bc_z0': script.take('normal'), 'bc_t': script.take('uniform'),
             'distill_noise': script.take('normal')}
    assert not script.log

    jtarget = jqc.critic_target_values(params, b['next_obs'], b['reward'],
                                       b['mask'], gamma_h, tgt_noise,
                                       cfg['q_agg'])
    opt = {'actor': optim.adam_init({
               'actor_bc_flow': params['actor_bc_flow'],
               'actor_onestep_flow': params['actor_onestep_flow']}),
           'critic': optim.adam_init(params['critic'])}
    new_params, _, _ = jqc.qc_update(params, opt, b['obs'], b['chunk'],
                                     jtarget, b['valid'], b['obs'],
                                     b['chunk'], b['step_valid'], noise, cfg)

    torch_after = cv.from_chunk_agent(agent)
    for k in ('actor_bc_flow', 'actor_onestep_flow', 'critic',
              'critic_target'):
        tree_rows(f'qc/{k}', torch_after[k], new_params[k], rows)
    for k in ('actor_bc_flow', 'actor_onestep_flow', 'critic'):
        masked_tree_rows(f'qc/{k}', torch_after[k], new_params[k],
                         captured['g'][k], rows_r)


def wm_step(rows, rows_r):
    model = hz.build_torch_tdmpc(seed=0, track_novelty=True)
    if DTYPE == 'float64':
        model.net.double()
        model.scale.value = model.scale.value.double()
    params = cv.from_tdmpc_nets(model.net)
    cfg = hz.wm_cfg_dict()
    rng = np.random.default_rng(43)
    b = hz.make_wm_batch(rng, B, dtype=NP_DTYPE)
    tt = {k: torch.from_numpy(v) for k, v in b.items()}

    captured = {}
    orig_main, orig_pi = model.opt.step, model.pi_opt.step

    def main_hook(*a, **k):
        with cv.grads_mode():
            captured['main'] = cv.from_tdmpc_nets(model.net)
        return orig_main(*a, **k)

    def pi_hook(*a, **k):
        with cv.grads_mode():
            captured['pi'] = cv.from_tdmpc_mlp(model.net.pi_net)
        return orig_pi(*a, **k)
    model.opt.step = main_hook
    model.pi_opt.step = pi_hook

    script = hz.ScriptedRNG(8, dtype=NP_DTYPE)
    with hz.scripted_torch_rng(script):
        model.update(tt['obs'], tt['next_obs'], tt['action'], tt['reward'],
                     tt['mask'], tt['valid'], metrics_on=False)
    model.opt.step, model.pi_opt.step = orig_main, orig_pi

    H = hz.CHUNK_LEN
    noise = {
        'td_eps': script.take('normal', (B * H, hz.ACTION_DIM)),
        'td_idx': script.take('perm')[:2],
        'q_masks': np.stack([script.take('dropout') for _ in range(H)]),
        'pi_eps': script.take('normal', (B, H + 1, hz.ACTION_DIM))
        .reshape(B * (H + 1), hz.ACTION_DIM),
        'pi_idx': script.take('perm')[:2],
        'pi_mask': script.take('dropout'),
    }
    assert not script.log

    opt = {'main_enc': optim.adam_init(params['encoder']),
           'main_rest': optim.adam_init({k: params[k] for k in
                                         ('dynamics', 'reward', 'Qs')}),
           'pi': optim.adam_init(params['pi_net'])}
    new_params, _, new_scale, new_ema, _ = jwm.wm_update(
        params, opt, 1.0, 1e-8, b, noise, cfg, track_novelty=True)

    torch_after = cv.from_tdmpc_nets(model.net)
    for k in ('encoder', 'dynamics', 'reward', 'Qs', 'Qs_target', 'pi_net'):
        tree_rows(f'wm/{k}', torch_after[k], new_params[k], rows)
    for k in ('encoder', 'dynamics', 'reward', 'Qs'):
        masked_tree_rows(f'wm/{k}', torch_after[k], new_params[k],
                         captured['main'][k], rows_r)
    masked_tree_rows('wm/pi_net', torch_after['pi_net'],
                     new_params['pi_net'], captured['pi'], rows_r)
    hz.rel_diff('wm/running_scale',
                model.scale.value.numpy(), np.asarray(new_scale), rows)
    hz.rel_diff('wm/novelty_ema', np.float64(model.data_disagreement),
                np.asarray(new_ema, dtype=np.float64), rows)


def main():
    print('jax devices:', jax.devices())
    print('torch cuda available:', torch.cuda.is_available())
    assert not torch.cuda.is_available()
    rows = []
    rows_r = {t: [] for t in THRESHOLDS}
    qc_step(rows, rows_r)
    wm_step(rows, rows_r)
    worst = hz.print_rows(
        f'E3 one-update equivalence (batch {B}, scripted noise, '
        f'dtype {DTYPE}):', rows, TOL)
    print('\nE3 RESTRICTED (supporting evidence per the E3 ruling): only '
          'elements with torch |g| above a threshold; target nets excluded '
          '- they are polyak mixes of checked tensors:')
    for t in THRESHOLDS:
        w = max(rows_r[t], key=lambda r: r[3])
        print(f'  |g| > {t:g}: worst {w[0]} rel diff {w[3]:.4g} over '
              f'{len(rows_r[t])} tensors')
    worst_r = max(rows_r[1e-6], key=lambda r: r[3])
    if DTYPE == 'float64':
        if worst[3] < TOL:
            print(f'E3 PASSED (float64 run, per ruling): every parameter '
                  f'below {TOL} relative after one optimizer step')
            return 0
        print(f'E3 FAILED: {worst[0]} at {worst[3]:.4g} >= {TOL}')
        return 1
    print(f'float32 full comparison (context; E3 itself passes via the '
          f'float64 run): worst {worst[0]} at {worst[3]:.4g}')
    if worst_r[3] < TOL:
        print(f'E3 float32 RESTRICTED PASSED: every |g|>1e-6 element below '
              f'{TOL} relative')
        return 0
    print(f'E3 float32 RESTRICTED FAILED: {worst_r[0]} at '
          f'{worst_r[3]:.4g} >= {TOL}')
    return 1


if __name__ == '__main__':
    sys.exit(main())

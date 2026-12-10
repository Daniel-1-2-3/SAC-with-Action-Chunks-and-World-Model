""" E4: 300 training updates on a fixed sequence of batches and noises
    saved from the reference, torch vs JAX, float32 exactly as specified.
    Interleaving mirrors the training loop (one QC update per step, one
    world-model update every tdmpc.train_every steps, novelty reference
    on). Compared per update: critic loss, actor loss, BC loss, every
    world-model loss term (consistency, reward, value, prior, total), mean
    Q (the critic_q metric) and the mean world-model value (the TD target
    mean, the value the target Q heads assign under the prior).

    Pass condition (fixed by the brief): relative difference below 1e-3
    for the first 100 updates. The full 300-update curve is written to
    /workspace/jax_checks/e4_curve.csv (falling back to the scratchpad if
    /workspace is absent) and summarized per 100-update block; drift after
    100 is expected, a jump is not.

    Run inside the JAX venv:
        /workspace/jax_venv/bin/python jax_engine/checks/e4_sequence.py
"""

import csv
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
from jax_engine import optim
from jax_engine import qc as jqc
from jax_engine import wm as jwm

torch.set_float32_matmul_precision('highest')

B = 64
N_UPDATES = 300
TOL_100 = 1e-3
TRAIN_EVERY = 2

QC_KEYS = ('critic_loss', 'actor_loss', 'bc_flow_loss', 'distill_loss',
           'critic_q', 'critic_target_q')
WM_KEYS = ('loss_total', 'loss_consistency', 'loss_reward', 'loss_value',
           'loss_pi', 'td_target_mean')


def out_path():
    base = pathlib.Path('/workspace/jax_checks')
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError:
        base = pathlib.Path(os.environ.get('E4_OUT', '.'))
    return base / 'e4_curve.csv'


def main():
    print('jax devices:', jax.devices())
    print('torch cuda available:', torch.cuda.is_available())
    assert not torch.cuda.is_available()

    agent = hz.build_torch_chunk_agent(seed=0)
    model = hz.build_torch_tdmpc(seed=0, track_novelty=True)
    qc_params = cv.from_chunk_agent(agent)
    wm_params = cv.from_tdmpc_nets(model.net)
    qc_cfg = hz.qc_cfg_dict()
    wm_cfg = hz.wm_cfg_dict()
    gamma_h = qc_cfg['gamma'] ** qc_cfg['chunk_len']
    H = hz.CHUNK_LEN

    opt_qc = {'actor': optim.adam_init({
                  'actor_bc_flow': qc_params['actor_bc_flow'],
                  'actor_onestep_flow': qc_params['actor_onestep_flow']}),
              'critic': optim.adam_init(qc_params['critic'])}
    opt_wm = {'main_enc': optim.adam_init(wm_params['encoder']),
              'main_rest': optim.adam_init({k: wm_params[k] for k in
                                            ('dynamics', 'reward', 'Qs')}),
              'pi': optim.adam_init(wm_params['pi_net'])}
    scale = 1.0
    ema = 1e-8

    @jax.jit
    def jqc_step(params, opt, b, target_q, noise):
        return jqc.qc_update(params, opt, b['obs'], b['chunk'], target_q,
                             b['valid'], b['obs'], b['chunk'],
                             b['step_valid'], noise, qc_cfg)

    @jax.jit
    def jqc_target(params, b, tgt_noise):
        return jqc.critic_target_values(params, b['next_obs'], b['reward'],
                                        b['mask'], gamma_h, tgt_noise,
                                        qc_cfg['q_agg'])

    @jax.jit
    def jwm_step(params, opt, scale, ema, b, noise):
        return jwm.wm_update(params, opt, scale, ema, b, noise, wm_cfg,
                             track_novelty=True)

    batch_rng = np.random.default_rng(100)
    rows = []
    for step in range(N_UPDATES):
        rec = {'update': step}
        # ---- world-model update first, every TRAIN_EVERY steps, as the
        # training loop does (experiment.py:311-314 order)
        if (step + 1) % TRAIN_EVERY == 0:
            wb = hz.make_wm_batch(batch_rng, B)
            wt = {k: torch.from_numpy(v) for k, v in wb.items()}
            script = hz.ScriptedRNG(20000 + step)
            with hz.scripted_torch_rng(script):
                tm = model.update(wt['obs'], wt['next_obs'], wt['action'],
                                  wt['reward'], wt['mask'], wt['valid'],
                                  metrics_on=True)
            noise = {
                'td_eps': script.take('normal', (B * H, hz.ACTION_DIM)),
                'td_idx': script.take('perm')[:2],
                'q_masks': np.stack([script.take('dropout')
                                     for _ in range(H)]),
                'pi_eps': script.take('normal', (B, H + 1, hz.ACTION_DIM))
                .reshape(B * (H + 1), hz.ACTION_DIM),
                'pi_idx': script.take('perm')[:2],
                'pi_mask': script.take('dropout'),
            }
            assert not script.log
            wm_params, opt_wm, scale, ema, jm = jwm_step(
                wm_params, opt_wm, scale, ema, wb, noise)
            tm['td_target_mean'] = tm['diagnosis/td_target_mean']
            for k in WM_KEYS:
                a, b_ = float(tm[k]), float(jm[k])
                rec[f'wm_{k}_torch'] = a
                rec[f'wm_{k}_jax'] = b_
                rec[f'wm_{k}_rel'] = abs(a - b_) / max(abs(a), 1e-8)

        # ---- QC update every step
        qb = hz.make_qc_batch(batch_rng, B)
        qt = {k: torch.from_numpy(v) for k, v in qb.items()}
        script = hz.ScriptedRNG(10000 + step)
        with hz.scripted_torch_rng(script):
            with torch.no_grad():
                target_q = qt['reward'] + gamma_h * qt['mask'] * \
                    agent.chunk_target_values(qt['next_obs'])
            tq = agent.update(qt['obs'], qt['chunk'], target_q, qt['valid'],
                              bc_feat=qt['obs'], bc_chunk=qt['chunk'],
                              bc_valid=qt['step_valid'], metrics_on=True)
            agent.update_target()
        tgt_noise = script.take('normal')
        noise = {'bc_z0': script.take('normal'),
                 'bc_t': script.take('uniform'),
                 'distill_noise': script.take('normal')}
        assert not script.log
        jtarget = jqc_target(qc_params, qb, tgt_noise)
        qc_params, opt_qc, jq = jqc_step(qc_params, opt_qc, qb, jtarget,
                                         noise)
        tq['critic_target_q'] = float(np.asarray(target_q).mean())
        jq = dict(jq)
        for k in QC_KEYS:
            a, b_ = float(tq[k]), float(jq[k])
            rec[f'qc_{k}_torch'] = a
            rec[f'qc_{k}_jax'] = b_
            rec[f'qc_{k}_rel'] = abs(a - b_) / max(abs(a), 1e-8)
        rows.append(rec)

    path = out_path()
    fields = sorted({k for r in rows for k in r},
                    key=lambda k: (k != 'update', k))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f'full 300-update curve written to {path}')

    rel_keys = [f'qc_{k}_rel' for k in QC_KEYS] + \
        [f'wm_{k}_rel' for k in WM_KEYS]
    print(f'\nE4 per-metric max relative difference by update block '
          f'(bound {TOL_100} for updates 1-100):')
    worst_100 = ('', 0.0)
    for k in rel_keys:
        blocks = []
        for lo, hi_ in ((0, 100), (100, 200), (200, 300)):
            vals = [r[k] for r in rows if k in r and lo <= r['update'] < hi_]
            blocks.append(max(vals) if vals else float('nan'))
        print(f'  {k:<28} 1-100: {blocks[0]:.3e}   101-200: '
              f'{blocks[1]:.3e}   201-300: {blocks[2]:.3e}')
        if blocks[0] == blocks[0] and blocks[0] > worst_100[1]:
            worst_100 = (k, blocks[0])
    print(f'worst metric in updates 1-100: {worst_100[0]} at '
          f'{worst_100[1]:.4g}')
    if worst_100[1] < TOL_100:
        print(f'E4 PASSED: every per-update metric below {TOL_100} relative '
              f'for the first 100 updates')
        return 0
    print(f'E4 FAILED: {worst_100[0]} at {worst_100[1]:.4g} >= {TOL_100}')
    return 1


if __name__ == '__main__':
    sys.exit(main())

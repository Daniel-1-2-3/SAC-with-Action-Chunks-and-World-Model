""" B1, the environment half: 50 online env steps for seed 3 run alone vs
    seed 3 inside a 6-seed batched process -- same keys, same env seeding.
    Compares, for seed 3: every selected chunk, every executed action,
    every stored online transition (bitwise), and the episode bookkeeping.
    No training updates here (the 300-update half lives in e8_e9_b123.py);
    selection uses fresh identical parameters, whose forward pass was
    measured bitwise-equal across vmap widths.

    Needs an OGBench dataset locally; on the sandbox's truncated copy run
    with JAX_ENGINE_ALLOW_UNOFFICIAL_DATA=1 (mechanism check, data content
    irrelevant).

    Run inside the JAX venv:
        /workspace/jax_venv/bin/python jax_engine/checks/b1_env.py
"""

import os
import pathlib
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import jax

jax.config.update('jax_default_matmul_precision', 'highest')

import jax.numpy as jnp
import numpy as np

N_STEPS = 50
ENV_NAME = os.environ.get('B1_ENV_NAME',
                          'cube-triple-play-singletask-task4-v0')


def run_seeds(seeds, config, qc_cfg, wm_cfg, sel_cfg, num_dyn):
    from jax_engine import engine as je
    from jax_engine import run as jrun
    envs = jrun.ParallelEnvs(config.general, config.noise, seeds)
    S = len(seeds)
    action_dim = qc_cfg['action_dim']
    chunk_len = qc_cfg['chunk_len']
    stacked = je.init_stacked(seeds, envs.obs_dim, action_dim, qc_cfg,
                              wm_cfg, num_dyn)
    select_fn = je.make_select_fn(qc_cfg, sel_cfg)
    obs = envs.reset(seeds=seeds)
    pos = np.full(S, chunk_len)
    chunks = np.zeros((S, chunk_len, action_dim), np.float32)
    log = {s: {'chunks': [], 'trans': []} for s in seeds}
    decision = 0
    for _ in range(N_STEPS):
        if (pos >= chunk_len).any():
            keys = jnp.stack([jax.random.fold_in(jax.random.fold_in(
                jax.random.PRNGKey(3), int(s)), decision) for s in seeds])
            decision += 1
            _, _, take, _ = select_fn(stacked['qc'], stacked['wm'],
                                      jnp.asarray(obs), keys,
                                      stacked['ema'], jnp.ones((S,)), True)
            fresh = np.asarray(take).reshape(S, chunk_len, action_dim)
            for i in range(S):
                if pos[i] >= chunk_len:
                    chunks[i] = fresh[i]
                    pos[i] = 0
                    log[seeds[i]]['chunks'].append(fresh[i].copy())
        acts = np.stack([chunks[i, pos[i]] for i in range(S)])
        pos += 1
        outs = envs.step(acts)
        for i, s in enumerate(seeds):
            nobs, r, term, trunc, _ = outs[i]
            log[s]['trans'].append((obs[i].copy(), acts[i].copy(),
                                    np.float32(r), nobs.copy(),
                                    bool(term), bool(trunc)))
            obs[i] = nobs
            if term or trunc:
                obs[i] = envs.reset_some([i])[i]
                pos[i] = chunk_len
    envs.close()
    return log


def main():
    print('jax devices:', jax.devices())
    from jax_engine import run as jrun
    from sac_chunked import experiment
    folder = pathlib.Path(__file__).resolve().parents[2]
    config = experiment.load_config(folder, [
        f'--general.env_name={ENV_NAME}',
        '--general.seed_from_offline=False',
        '--general.wandb_mode=disabled'])
    qc_cfg, wm_cfg = jrun.cfgs_from_config(config, 5)
    probe = jrun.ParallelEnvs(config.general, config.noise, [3])
    qc_cfg['action_dim'] = probe.action_dim
    probe.close()
    sel_cfg = {'n_candidates': int(config.chunk.select_n), 'beta': 1.0,
               'nu_cap': 1.0}
    num_dyn = int(config.wm_explore.num_dyn)

    alone = run_seeds([3], config, qc_cfg, wm_cfg, sel_cfg, num_dyn)
    six = run_seeds([0, 1, 2, 3, 4, 5], config, qc_cfg, wm_cfg, sel_cfg,
                    num_dyn)

    a, b = alone[3], six[3]
    ok = len(a['chunks']) == len(b['chunks'])
    for ca, cb in zip(a['chunks'], b['chunks']):
        ok &= np.array_equal(ca, cb)
    worst = 0.0
    for ta, tb in zip(a['trans'], b['trans']):
        for xa, xb in zip(ta, tb):
            xa, xb = np.asarray(xa, np.float64), np.asarray(xb, np.float64)
            ok_i = np.array_equal(xa, xb)
            if not ok_i:
                worst = max(worst, float(np.abs(xa - xb).max()))
                ok = False
    print(f'\nB1 (env half): {N_STEPS} online env steps, seed 3 alone vs '
          f'inside 6 seeds: {len(a["chunks"])} decisions, '
          f'{len(a["trans"])} transitions compared')
    if ok:
        print('B1 (env half) PASSED: selected chunks, executed actions and '
              'stored transitions bitwise identical')
        return 0
    print(f'B1 (env half) FAILED: worst abs diff {worst:.3e}')
    return 1


if __name__ == '__main__':
    sys.exit(main())

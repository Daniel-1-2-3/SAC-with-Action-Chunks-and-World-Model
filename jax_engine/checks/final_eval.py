""" A larger final evaluation of saved policies: every checkpoint plays the
    same starting states, bonus off, exactly as the runs' own evals select
    (QC arms: best of 32 flow samples; SQC arms: best of 16 actor samples).
    Reads checkpoints only; trains nothing. Writes one row per episode.

    Usage: python -m jax_engine.checks.final_eval ENV EPISODES OUT_CSV CKPT...
    A checkpoint is named after its folder.
    FLOW=1 in the environment also plays every SQC checkpoint the way QC picks
    (best of 32 flow samples, same critic), as <name>_flow: whether the critic
    or the one-step actor is what limits it. """

import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import csv
import pathlib
import sys
import time

from jax_engine.checks.bonus_cost import free_gb


def main(env_name, episodes, out_csv, paths):
    free, need = free_gb(), 7 + 3 * len(paths) * (
        2 if os.environ.get('FLOW') == '1' else 1)  # measured: 0.7 GB per env
    print(f'free RAM {free:.0f} GB')
    if free < need:
        raise SystemExit(f'under {need} GB free: not starting, it could crash '
                         'training runs on this pod')
    import jax.numpy as jnp
    import numpy as np

    from jax_engine import engine as je
    from jax_engine import run as jrun
    from jax_engine.config import load_config

    root = pathlib.Path(__file__).resolve().parents[2]
    config = load_config(root, [f'--general.env_name={env_name}'])
    def picks_like_qc(extra):
        # a qc_sqc checkpoint picks like SQC once it has switched
        return extra['arm'] in jrun.QC_ARMS and not extra.get('sqc_stage')

    runs = [(pathlib.Path(p).parent.name, je.load_checkpoint(p), False)
            for p in paths]
    if os.environ.get('FLOW') == '1':
        runs += [(n + '_flow', x, True) for n, x, _ in runs
                 if not picks_like_qc(x[1])]
    names = [n for n, _, _ in runs]
    loaded = [x for _, x, _ in runs]
    seeds = loaded[0][1]['seeds']
    S, M = len(seeds), len(runs)
    assert all(x['seeds'] == seeds for _, x in loaded)
    envs = jrun.ParallelEnvs(config.general, seeds * M)
    L, A = int(config.chunk.chunk_len), envs.action_dim
    qc_cfg, _ = jrun.cfgs_from_config(config, A)
    fns = []
    for name, (_, extra), flow in runs:
        qc = flow or picks_like_qc(extra)
        cfg = {'n_candidates': int(config.chunk.qc_num_samples if qc
                                   else config.chunk.select_n), 'beta': 0.0}
        if qc:
            cfg['candidate_source'] = 'bc'
        fns.append(je.make_select_fn(qc_cfg, cfg))
        print(f'{name}: arm {extra["arm"]}, {extra["replay_n_added"]} online '
              f'steps, best of {cfg["n_candidates"]}')
    zero = jnp.zeros(S, jnp.float32)
    wins, t0 = np.zeros((M, S, episodes)), time.time()
    for ep in range(episodes):
        obs = envs.reset(seeds=[800_000_000 + 100_000 * int(s) + ep
                                for s in seeds] * M)
        alive, k = np.ones(M * S, bool), 0
        while alive.any():
            keys = jnp.stack([jrun._folded_key(16, (int(s), ep, k))
                              for s in seeds])
            acts = [np.asarray(fn(
                st['qc'], st['wm'], jnp.asarray(obs[m * S:(m + 1) * S]), keys,
                zero, zero, zero, False, None)[2]).reshape(S, L, A)
                for m, (fn, (st, _)) in enumerate(zip(fns, loaded))]
            acts, k = np.concatenate(acts), k + 1
            for j in range(L):
                if not alive.any():
                    break
                for i, o in enumerate(envs.step(acts[:, j], alive=alive)):
                    if o is None:
                        continue
                    obs[i] = o[0]
                    wins[i // S, i % S, ep] = max(wins[i // S, i % S, ep],
                                                  float(o[4]))
                    if o[2] or o[3]:
                        alive[i] = False
        n = ep + 1
        if n % 20 == 0 or n == episodes:
            print(f'{n} episodes per seed, {(time.time() - t0) / 60:.0f} min')
            for m, name in enumerate(names):
                w = wins[m, :, :n]
                print(f'   {name:16s} '
                      + '  '.join(f'seed{s} {100 * w[i].mean():3.0f}%'
                                  for i, s in enumerate(seeds))
                      + f'   average {100 * w.mean():.1f}%', flush=True)
    envs.close()
    with open(out_csv, 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['run', 'seed', 'episode', 'success'])
        for m, name in enumerate(names):
            for i, s in enumerate(seeds):
                for ep in range(episodes):
                    out.writerow([name, s, ep, int(wins[m, i, ep])])
    print('FINAL EVAL DONE', out_csv)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:])

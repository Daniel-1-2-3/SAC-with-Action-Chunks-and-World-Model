""" The JAX half of bench_engines.py: explore_v1 arm, N seeds batched in
    one process. Same protocol as bench_torch_part.py (warmup untimed,
    5000 offline + 5000 online timed with block_until_ready() at the
    boundaries, eval excluded, per-section split from a separate
    instrumented segment). Run inside the JAX venv via bench_engines.py.
"""

import argparse
import json
import os
import pathlib
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('WANDB_BASE_URL', 'https://api.wandb.ai')

import jax
import jax.numpy as jnp
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--warmup', type=int, default=1000)
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--split-steps', type=int, default=500)
    ap.add_argument('--parse-only', action='store_true',
                    help='print the parsed arguments and exit (command '
                         'verification)')
    ap.add_argument('overrides', nargs='*')
    args, unknown = ap.parse_known_args()
    for u in unknown:
        if not u.startswith('--'):
            ap.error(f'unrecognized argument: {u}')
    args.overrides = list(args.overrides) + list(unknown)
    if args.parse_only:
        print(f'parse OK: overrides={args.overrides}')
        raise SystemExit(0)

    print('jax devices:', jax.devices())
    on_gpu = any(d.platform == 'gpu' for d in jax.devices())
    if not on_gpu and not os.environ.get('BENCH_ALLOW_CPU'):
        raise SystemExit('no GPU; BENCH_ALLOW_CPU=1 only for script tests')

    from jax_engine import engine as je
    from jax_engine import replay as jr
    from jax_engine import run as jrun
    from jax_engine import select as js
    from sac_chunked import experiment

    folder = pathlib.Path(__file__).resolve().parent
    config = experiment.load_config(folder, ['--general.wandb_mode=disabled']
                                    + list(args.overrides))
    general = config.general
    seeds = list(range(args.seeds))
    S = len(seeds)
    chunk_len = int(config.chunk.chunk_len)

    envs = jrun.ParallelEnvs(general, config.noise, seeds,
                             with_dataset_from_first=True)
    dataset = envs.dataset
    obs_dim = dataset['observations'].shape[1]
    action_dim = dataset['actions'].shape[1]
    qc_cfg, wm_cfg = jrun.cfgs_from_config(config, action_dim)
    offline = jr.prepare_offline(dataset)
    replay = jr.SeedBatchedReplay(
        offline, S, chunk_len,
        capacity_cfg=int(config.chunk.replay_capacity),
        online_capacity=args.warmup + args.steps + args.split_steps + 64,
        chunk_online_frac=float(config.chunk.online_frac))
    e = config.wm_explore
    stacked = je.init_stacked(seeds, obs_dim, action_dim, qc_cfg, wm_cfg,
                              int(e.num_dyn))
    qc_step, wm_step = je.make_update_fns(qc_cfg, wm_cfg, track_novelty=True)
    sel_cfg = {'n_candidates': int(config.chunk.select_n),
               'beta': float(e.beta), 'nu_cap': float(e.nu_cap)}
    select_fn = je.make_select_fn(qc_cfg, sel_cfg)
    bandits = [js.EpisodeBandit(int(e.bandit_window), float(e.bandit_c))
               for _ in seeds]
    gens = [np.random.default_rng(int(s)) for s in seeds]

    def block(x):
        jax.block_until_ready(jax.tree.leaves(x)[0])

    def keys(base, step):
        return jnp.stack([jax.random.fold_in(jax.random.fold_in(
            jax.random.PRNGKey(base), int(s)), step) for s in seeds])

    counter = {'step': 0}

    def offline_step(i):
        nonlocal stacked
        t = config.tdmpc
        if i % int(t.train_every) == 0:
            ws = replay.starts(int(t.batch_size), int(t.horizon), gens,
                               online_frac=float(t.online_frac))
            stacked, _ = wm_step(stacked, replay.gather_windows(ws),
                                 keys(2, i))
        cs = replay.starts(int(config.chunk.batch_size), chunk_len, gens)
        stacked, _ = qc_step(stacked,
                             replay.gather_chunks(cs, qc_cfg['gamma']),
                             keys(1, i))

    obs = envs.reset(seeds=seeds)
    pos = np.full(S, chunk_len)
    chunks = np.zeros((S, chunk_len, action_dim), np.float32)
    for b in bandits:
        b.begin_episode()

    def online_step(i, timers=None):
        nonlocal stacked, obs
        t0 = time.perf_counter()
        if (pos >= chunk_len).any():
            counter['step'] += 1
            emas = stacked['ema']
            gs = jnp.asarray([b.gate for b in bandits], jnp.float32)
            _idx, _crit_idx, take, _ = select_fn(
                stacked['qc'], stacked['wm'], jnp.asarray(obs),
                keys(3, counter['step']), emas, gs, True)
            fresh = np.asarray(take).reshape(S, chunk_len, action_dim)
            for k in range(S):
                if pos[k] >= chunk_len:
                    chunks[k] = fresh[k]
                    pos[k] = 0
        if timers is not None:
            block(stacked['ema'])
            timers['candidate_scoring'] += time.perf_counter() - t0
        acts = np.stack([chunks[k, pos[k]] for k in range(S)])
        pos[:] += 1
        t0 = time.perf_counter()
        outs = envs.step(acts)
        if timers is not None:
            timers['env_stepping'] += time.perf_counter() - t0
        rewards = np.asarray([o[1] for o in outs], np.float32)
        terms = np.asarray([o[2] for o in outs])
        truncs = np.asarray([o[3] for o in outs])
        next_obs = np.stack([o[0] for o in outs])
        replay.add_batch(obs, acts, rewards, next_obs, terms, truncs)
        done = terms | truncs
        if done.any():
            idxs = [k for k in range(S) if done[k]]
            for k in idxs:
                bandits[k].report_episode_return(0.0)
                bandits[k].begin_episode()
                pos[k] = chunk_len
            resets = envs.reset_some(idxs)
            for k, o in resets.items():
                next_obs[k] = o
        obs = next_obs
        t0 = time.perf_counter()
        t = config.tdmpc
        if i % int(t.train_every) == 0:
            ws = replay.starts(int(t.batch_size), int(t.horizon), gens,
                               online_frac=float(t.online_frac))
            stacked, _ = wm_step(stacked, replay.gather_windows(ws),
                                 keys(4, i))
        if timers is not None:
            block(stacked['ema'])
            timers['world_model_update'] += time.perf_counter() - t0
            t0 = time.perf_counter()
        cs = replay.starts(int(config.chunk.batch_size), chunk_len, gens)
        stacked, _ = qc_step(stacked,
                             replay.gather_chunks(cs, qc_cfg['gamma']),
                             keys(5, i))
        if timers is not None:
            block(stacked['ema'])
            timers['critic_actor_update'] += time.perf_counter() - t0

    # ------------------------------------------------------------- warmup
    for i in range(1, args.warmup // 2 + 1):
        offline_step(i)
    for i in range(1, args.warmup - args.warmup // 2 + 1):
        online_step(i)
    block(stacked)
    caches_before = (qc_step._cache_size(), wm_step._cache_size(),
                     select_fn._cache_size())

    t0 = time.perf_counter()
    for i in range(1, args.steps + 1):
        offline_step(100000 + i)
    block(stacked)
    offline_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    for i in range(1, args.steps + 1):
        online_step(200000 + i)
    block(stacked)
    online_s = time.perf_counter() - t0
    caches_after = (qc_step._cache_size(), wm_step._cache_size(),
                    select_fn._cache_size())

    timers = {'env_stepping': 0.0, 'critic_actor_update': 0.0,
              'world_model_update': 0.0, 'candidate_scoring': 0.0}
    t0 = time.perf_counter()
    for i in range(1, args.split_steps + 1):
        online_step(300000 + i, timers=timers)
    block(stacked)
    split_total = time.perf_counter() - t0
    timers['other'] = split_total - sum(timers.values())

    peak = 0
    try:
        stats = jax.local_devices()[0].memory_stats()
        peak = int(stats.get('peak_bytes_in_use', 0))
    except (AttributeError, TypeError):
        pass

    out = {
        'engine': 'jax', 'seeds': S,
        'warmup_steps': args.warmup,
        'warmup_composition': 'half offline-style, half online-style',
        'timed_steps': args.steps,
        'offline_s': offline_s, 'online_s': online_s,
        's_per_10k_offline': offline_s / args.steps * 10000,
        's_per_10k_online': online_s / args.steps * 10000,
        's_per_10k_online_per_seed': online_s / args.steps * 10000 / S,
        'split_online_steps': args.split_steps,
        'split_note': 'separate per-call-synced segment; headline numbers '
                      'are the clean phase timings above',
        'split_s': timers,
        'compilations_after_warmup': sum(caches_after)
        - sum(caches_before),
        'jit_cache_sizes': {'before': caches_before, 'after': caches_after},
        'peak_gpu_bytes': peak,
    }
    pathlib.Path(args.out).parent.mkdir(parents=True,
                                        exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'wrote {args.out}')
    envs.close()


if __name__ == '__main__':
    main()

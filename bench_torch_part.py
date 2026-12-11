""" The PyTorch half of bench_engines.py: explore_v1 arm, 1 seed. Writes a
    JSON fragment; bench_engines.py merges and prints the table. Run via
    bench_engines.py, not directly (it still works directly for smokes).

    Protocol (fixed by the brief): warmup steps untimed (compilation
    happens there; split 50/50 between offline- and online-style steps so
    both code paths compile), then 5000 offline steps and 5000 online
    steps timed with torch.cuda.synchronize() at the boundaries, eval
    excluded. The per-section split comes from a separate instrumented
    segment with per-call synchronization (stated in the JSON: per-call
    syncs distort totals, so the clean phase timings are the headline).
"""

import argparse
import json
import os
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('WANDB_BASE_URL', 'https://api.wandb.ai')

import numpy as np
import torch


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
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

    import pathlib

    from arms.wm_explore import WMExploreArm
    from sac_chunked import experiment
    from sac_chunked.replay import ChunkTransitionReplay

    print('torch.cuda.is_available():', torch.cuda.is_available())
    if not torch.cuda.is_available() \
            and not os.environ.get('BENCH_ALLOW_CPU'):
        raise SystemExit('no GPU; BENCH_ALLOW_CPU=1 only for script tests')

    folder = pathlib.Path(__file__).resolve().parent
    config = experiment.load_config(folder, ['--general.wandb_mode=disabled']
                                    + list(args.overrides))
    general = config.general
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_float32_matmul_precision('high')
    rng = np.random.default_rng(config.seed)
    env, dataset = experiment.build_env(general, config.noise, config.seed)
    env.action_space.seed(config.seed)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    capacity = max(config.chunk.replay_capacity,
                   len(dataset['observations']) + 1)
    replay = ChunkTransitionReplay(obs_dim, action_dim,
                                   config.chunk.chunk_len,
                                   capacity=capacity,
                                   online_frac=config.chunk.online_frac)
    replay.seed_from_offline(dataset)
    arm = WMExploreArm(config, obs_dim, action_dim, device, rng)
    chunk_len = config.chunk.chunk_len

    def offline_step(i):
        if i % config.tdmpc.train_every == 0:
            arm.model_update(replay, metrics_on=False)
        experiment.agent_update(arm, replay, metrics_on=False)

    state = {'obs': None, 'chunk': None, 'pos': chunk_len, 'step': 0}
    obs0, _ = env.reset(seed=config.seed)
    state['obs'] = np.asarray(obs0, np.float32)

    def online_step(i, timers=None):
        t0 = time.perf_counter()
        if state['pos'] >= chunk_len:
            state['chunk'] = arm.selector.select(state['obs'])
            state['pos'] = 0
        if timers is not None:
            sync()
            timers['candidate_scoring'] += time.perf_counter() - t0
        action = state['chunk'][state['pos']]
        state['pos'] += 1
        t0 = time.perf_counter()
        next_obs, reward, term, trunc, _ = env.step(action)
        if timers is not None:
            timers['env_stepping'] += time.perf_counter() - t0
        replay.add(state['obs'], action, reward,
                   np.asarray(next_obs, np.float32), term, trunc)
        state['obs'] = np.asarray(next_obs, np.float32)
        if term or trunc:
            o, _ = env.reset()
            state['obs'] = np.asarray(o, np.float32)
            state['pos'] = chunk_len
        t0 = time.perf_counter()
        if i % config.tdmpc.train_every == 0:
            arm.model_update(replay, metrics_on=False)
        if timers is not None:
            sync()
            timers['world_model_update'] += time.perf_counter() - t0
            t0 = time.perf_counter()
        experiment.agent_update(arm, replay, metrics_on=False)
        if timers is not None:
            sync()
            timers['critic_actor_update'] += time.perf_counter() - t0

    # ------------------------------------------------------------- warmup
    for i in range(1, args.warmup // 2 + 1):
        offline_step(i)
    for i in range(1, args.warmup - args.warmup // 2 + 1):
        online_step(i)
    sync()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    from torch._dynamo.utils import counters as dynamo_counters
    compiles_before = sum(dynamo_counters['stats'].values())

    # ------------------------------------------------- clean phase timings
    t0 = time.perf_counter()
    for i in range(1, args.steps + 1):
        offline_step(i)
    sync()
    offline_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    for i in range(1, args.steps + 1):
        online_step(i)
    sync()
    online_s = time.perf_counter() - t0
    compiles_after = sum(dynamo_counters['stats'].values())

    # --------------------------------------------------- instrumented split
    timers = {'env_stepping': 0.0, 'critic_actor_update': 0.0,
              'world_model_update': 0.0, 'candidate_scoring': 0.0}
    t0 = time.perf_counter()
    for i in range(1, args.split_steps + 1):
        online_step(i, timers=timers)
    sync()
    split_total = time.perf_counter() - t0
    timers['other'] = split_total - sum(timers.values())

    out = {
        'engine': 'pytorch', 'seeds': 1,
        'warmup_steps': args.warmup,
        'warmup_composition': 'half offline-style, half online-style',
        'timed_steps': args.steps,
        'offline_s': offline_s, 'online_s': online_s,
        's_per_10k_offline': offline_s / args.steps * 10000,
        's_per_10k_online': online_s / args.steps * 10000,
        's_per_10k_online_per_seed': online_s / args.steps * 10000,
        'split_online_steps': args.split_steps,
        'split_note': 'separate per-call-synced segment; headline numbers '
                      'are the clean phase timings above',
        'split_s': timers,
        'compilations_after_warmup': compiles_after - compiles_before,
        'peak_gpu_bytes': (torch.cuda.max_memory_allocated()
                           if torch.cuda.is_available() else 0),
    }
    pathlib.Path(args.out).parent.mkdir(parents=True,
                                        exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'wrote {args.out}')
    env.close()


if __name__ == '__main__':
    main()

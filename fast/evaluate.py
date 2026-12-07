""" Parallel evaluation: all seeds' eval episodes at once, batched policy
    calls per decision, with the old sac_chunked/evaluation_chunk.py
    semantics -- plain critic best-of-N over actor candidates, no tree,
    success = any step's info['success'], coherence from the end-effector
    track via the old temporal_coherence, return and length summed the
    same way.

    Episodes run in waves over a reusable worker pool (engine.env_workers
    processes). Inside a wave every running episode is at the same chunk
    offset (episodes only ever leave the wave, never restart inside it),
    so each decision is one grouped policy call: states grouped by seed,
    padded to the widest group, one act_best_of_n_grouped call.

    Eval environment seeding: the old eval resets one environment 20 times
    in sequence, so parallel episodes cannot reproduce its exact starting
    positions. Episode k of the seed with value v at the run's eval_index
    e resets with

        eval_seed = 1_000_000 * (v + 1) + 1_000 * e + k

    which is deterministic and collision-free for v, e < 1000 and
    k < 1000.

    Candidate noise during evaluation comes from a dedicated per-episode
    generator seeded with the same formula (never from the agent's per-seed
    training generators): every episode's noise stream then depends only on
    (seed value, eval index, episode), not on which other seeds or episodes
    share the wave, so a seed's whole run is identical whether it trains
    alone or stacked with others. """

import numpy as np
import torch

from sac_chunked.chunk_utils import temporal_coherence


def evaluation_environment_seed(seed_value, eval_index, episode_index):
    return 1_000_000 * (int(seed_value) + 1) + 1_000 * int(eval_index) \
        + int(episode_index)


def evaluate_parallel(pool, agent, seed_values, eval_episodes, chunk_len,
                      action_dim, eef_slice, eval_index, select_n,
                      record_video=False):
    """ Returns one result dictionary per seed, keyed like the old
        eval_chunk_in_env: mean_return, success_rate, coherence,
        mean_episode_len, video. """
    num_seeds = len(seed_values)
    assignments = [(seed_position, episode)
                   for seed_position in range(num_seeds)
                   for episode in range(eval_episodes)]
    returns = [[] for _ in range(num_seeds)]
    successes = [[] for _ in range(num_seeds)]
    lengths = [[] for _ in range(num_seeds)]
    coherences = [[] for _ in range(num_seeds)]
    frames = [None] * num_seeds

    for wave_start in range(0, len(assignments), pool.count):
        wave = assignments[wave_start:wave_start + pool.count]
        workers = list(range(len(wave)))
        seeds = [evaluation_environment_seed(seed_values[s], eval_index, k)
                 for s, k in wave]
        observations = pool.reset(workers, seeds=seeds)
        noise_generators = []
        for episode_seed in seeds:
            generator = torch.Generator(device=agent.device)
            generator.manual_seed(episode_seed)
            noise_generators.append(generator)
        running = list(range(len(wave)))
        ep_return = np.zeros(len(wave))
        ep_success = np.zeros(len(wave), dtype=bool)
        ep_length = np.zeros(len(wave), dtype=np.int64)
        eef_tracks = [[] for _ in wave]
        video = [wave[i][1] == 0 and record_video and frames[wave[i][0]] is None
                 for i in range(len(wave))]
        for i in running:
            if video[i]:
                frames[wave[i][0]] = [pool.render(workers[i])]
        chunks = np.zeros((len(wave), chunk_len, action_dim), dtype=np.float32)
        step_in_chunk = 0

        while running:
            for i in running:
                eef_tracks[i].append(
                    observations[i][eef_slice[0]:eef_slice[1]].copy())
            if step_in_chunk == 0:
                _decide(agent, observations, running, wave, chunks, select_n,
                        noise_generators)
            actions = [chunks[i, step_in_chunk] for i in running]
            obs, rewards, terminated, truncated, success = pool.step(
                [workers[i] for i in running], actions)
            for position, i in enumerate(running):
                observations[i] = obs[position]
                ep_return[i] += rewards[position]
                ep_success[i] |= bool(success[position])
                ep_length[i] += 1
                if video[i]:
                    frames[wave[i][0]].append(pool.render(workers[i]))
            done = [i for position, i in enumerate(running)
                    if terminated[position] or truncated[position]]
            for i in done:
                seed_position, _ = wave[i]
                returns[seed_position].append(float(ep_return[i]))
                successes[seed_position].append(float(ep_success[i]))
                lengths[seed_position].append(int(ep_length[i]))
                coherences[seed_position].append(temporal_coherence(
                    np.stack(eef_tracks[i]), stride=5))
            running = [i for position, i in enumerate(running)
                       if not (terminated[position] or truncated[position])]
            step_in_chunk = (step_in_chunk + 1) % chunk_len

    results = []
    for seed_position in range(num_seeds):
        video = None
        if frames[seed_position]:
            video = np.stack(frames[seed_position]).astype(np.uint8)
            video = video.transpose(0, 3, 1, 2)
        results.append({
            'mean_return': float(np.mean(returns[seed_position])),
            'success_rate': float(np.mean(successes[seed_position])),
            'coherence': float(np.mean(coherences[seed_position])),
            'mean_episode_len': float(np.mean(lengths[seed_position])),
            'video': video,
        })
    return results


def _decide(agent, observations, running, wave, chunks, select_n,
            noise_generators):
    """ One grouped policy call for every running episode: states grouped
        by seed, padded to the widest group. Candidate noise is drawn from
        each episode's own generator (padding columns stay zero and their
        picks are discarded), so no draw depends on the wave's makeup. """
    by_seed = {}
    for i in running:
        by_seed.setdefault(wave[i][0], []).append(i)
    seed_positions = sorted(by_seed)
    widest = max(len(v) for v in by_seed.values())
    obs_dim = observations[running[0]].shape[-1]
    feat = np.zeros((len(seed_positions), widest, obs_dim), dtype=np.float32)
    noises = torch.zeros((len(seed_positions), widest * select_n,
                          agent.chunk_dim), device=agent.device)
    for row, seed_position in enumerate(seed_positions):
        for column, i in enumerate(by_seed[seed_position]):
            feat[row, column] = observations[i]
            noises[row, column * select_n:(column + 1) * select_n] = \
                torch.randn(select_n, agent.chunk_dim, device=agent.device,
                            generator=noise_generators[i])
    feat_t = torch.as_tensor(feat, device=agent.device)
    out = agent.act_best_of_n_grouped(feat_t, select_n,
                                      seed_indices=seed_positions,
                                      noises=noises)
    out = out.cpu().numpy()
    for row, seed_position in enumerate(seed_positions):
        for column, i in enumerate(by_seed[seed_position]):
            chunks[i] = out[row, column]

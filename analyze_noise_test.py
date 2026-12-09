""" The noise test's answer, from the final evaluations of every run.

    Expects, under --runs_root, one folder per run named
    noise{LEVEL}_chunk{LEN}_seed{SEED} (the launch script's names) holding
    evaluate_final.py's output: final_eval_full_chunk.json for every run
    and final_eval_every_step.json for the chunk-length-5 runs. Episode e
    at a noise level used the same reset seed in every run, so episodes
    pair across runs; training seeds pair across arms and levels.

    For each noise level:
      chunking advantage   = success(chunk 5, full chunks) - success(chunk 1)
      every-step advantage = success(chunk 5, every step)  - success(chunk 1)
    with 95% bootstrap intervals that resample seeds, and episodes within
    seeds, keeping episodes paired across runs. Then the verdict lines:
    whether the test is informative at noise 0, whether the chunking
    advantage drops from noise 0 to the highest level, where the loss comes
    from, and the luck measurements as context.

      python analyze_noise_test.py --runs_root=/workspace/noise_runs \
        --noise_levels=0.00,0.10,0.20 --luck_root=/workspace/noise_data
"""

import json
import os
import pathlib

import numpy as np
from absl import app, flags

FLAGS = flags.FLAGS

flags.DEFINE_string('runs_root', '/workspace/noise_runs',
                    'Folder with one run folder per grid point.')
flags.DEFINE_string('luck_root', '',
                    'Folder with sigma{LEVEL}/luck.json per level '
                    '(context lines; empty skips them).')
flags.DEFINE_string('noise_levels', '',
                    'Comma-separated levels, e.g. 0.00,0.10,0.20; '
                    'empty discovers them from the run folder names.')
flags.DEFINE_string('seeds', '1,2,3', 'Training seeds of the grid.')
flags.DEFINE_integer('bootstrap_samples', 10000, 'Bootstrap draws.')
flags.DEFINE_integer('bootstrap_seed', 0, 'Bootstrap generator seed.')


def load_successes(runs_root, level, chunk_len, seeds, execution):
    """ (seeds, episodes) success matrix for one arm at one level. """
    rows = []
    episodes = None
    for seed in seeds:
        run_dir = pathlib.Path(runs_root) / f'noise{level}_chunk{chunk_len}_seed{seed}'
        path = run_dir / f'final_eval_{execution}.json'
        with open(path) as handle:
            payload = json.load(handle)
        successes = np.asarray(payload['episode_successes'], dtype=np.float64)
        if episodes is None:
            episodes = len(successes)
        if len(successes) != episodes:
            raise ValueError(f'{path} has {len(successes)} episodes, '
                             f'expected {episodes}')
        rows.append(successes)
    return np.stack(rows)


def advantage_samples(chunked, single, seed_draws, episode_draws):
    """ Bootstrap samples of mean(chunked) - mean(single), paired: the same
        resampled seeds and episode indices read both matrices. """
    difference = chunked - single              # (seeds, episodes), paired
    drawn = difference[seed_draws[:, :, None],
                       episode_draws[:, None, :]]   # (B, seeds, episodes)
    return drawn.mean(axis=(1, 2))


def interval(samples):
    return (float(np.percentile(samples, 2.5)),
            float(np.percentile(samples, 97.5)))


def main(_):
    seeds = [int(s) for s in FLAGS.seeds.split(',')]
    runs_root = FLAGS.runs_root
    if FLAGS.noise_levels:
        levels = FLAGS.noise_levels.split(',')
    else:
        names = [p.name for p in pathlib.Path(runs_root).iterdir()
                 if p.name.startswith('noise')]
        levels = sorted({name.split('_')[0][len('noise'):] for name in names},
                        key=float)
    if len(levels) < 2:
        raise ValueError(f'need at least two noise levels, found {levels}')

    generator = np.random.default_rng(FLAGS.bootstrap_seed)
    draws = FLAGS.bootstrap_samples
    seed_draws = generator.integers(0, len(seeds), size=(draws, len(seeds)))

    per_level = {}
    for level in levels:
        chunk5_full = load_successes(runs_root, level, 5, seeds, 'full_chunk')
        chunk5_every = load_successes(runs_root, level, 5, seeds, 'every_step')
        chunk1 = load_successes(runs_root, level, 1, seeds, 'full_chunk')
        episodes = chunk1.shape[1]
        episode_draws = generator.integers(0, episodes, size=(draws, episodes))
        per_level[level] = {
            'chunk5_full': chunk5_full.mean(),
            'chunk5_every': chunk5_every.mean(),
            'chunk1': chunk1.mean(),
            'chunking_advantage': advantage_samples(
                chunk5_full, chunk1, seed_draws, episode_draws),
            'every_step_advantage': advantage_samples(
                chunk5_every, chunk1, seed_draws, episode_draws),
        }

    header = (f'{"noise":>6} {"chunk5":>8} {"chunk1":>8} {"every":>8} '
              f'{"chunk adv [95% CI]":>26} {"every-step adv [95% CI]":>26}')
    print(header)
    for level in levels:
        row = per_level[level]
        chunk_adv = row['chunking_advantage']
        every_adv = row['every_step_advantage']
        chunk_low, chunk_high = interval(chunk_adv)
        every_low, every_high = interval(every_adv)
        print(f'{level:>6} {row["chunk5_full"]:>8.3f} {row["chunk1"]:>8.3f} '
              f'{row["chunk5_every"]:>8.3f} '
              f'{chunk_adv.mean():>+8.3f} [{chunk_low:+.3f}, {chunk_high:+.3f}] '
              f'{every_adv.mean():>+8.3f} [{every_low:+.3f}, {every_high:+.3f}]')
    print()

    first, last = levels[0], levels[-1]
    adv0 = per_level[first]['chunking_advantage']
    adv0_low, adv0_high = interval(adv0)
    informative = adv0_low > 0.0
    print(f'1. Test is informative: chunking advantage at noise {first} is '
          f'{adv0.mean():+.3f} [{adv0_low:+.3f}, {adv0_high:+.3f}] -> '
          + ('YES' if informative else
         'NO: this task cannot show a drop, the result is inconclusive.'))

    drop = adv0 - per_level[last]['chunking_advantage']
    drop_low, drop_high = interval(drop)
    drops = drop_low > 0.0
    print(f'2. Chunking loses ground under noise: drop from {first} to {last} '
          f'is {drop.mean():+.3f} [{drop_low:+.3f}, {drop_high:+.3f}] -> '
          + ('YES' if drops else 'NO'))

    if drops:
        every_drop = (per_level[first]['every_step_advantage']
                      - per_level[last]['every_step_advantage'])
        every_low, every_high = interval(every_drop)
        print(f'3. Where the loss comes from: the every-step advantage drop '
              f'is {every_drop.mean():+.3f} [{every_low:+.3f}, {every_high:+.3f}].')
        if every_low > 0.0:
            print('   The every-step advantage also drops: the critic '
                  'learned worse from the noisy data. A world-model '
                  'correction of the critic would target this.')
        else:
            print('   The every-step advantage does not drop: the loss '
                  'comes from running chunks blind at test time.')

    if FLAGS.luck_root:
        print('4. Luck at each level (context only, not evidence):')
        for level in levels:
            luck_path = os.path.join(FLAGS.luck_root, f'sigma{level}',
                                     'luck.json')
            if not os.path.exists(luck_path):
                print(f'   {level}: no luck.json at {luck_path}')
                continue
            with open(luck_path) as handle:
                luck = json.load(handle)
            moving = luck.get('cube_moving_windows', {})
            if moving.get('count', 0) > 0:
                reward_luck = moving['reward_luck']
                print(f"   {level}: reward luck (cube-moving windows) mean "
                      f"{reward_luck['mean']:+.4f} p90 {reward_luck['p90']:+.4f} "
                      f"p99 {reward_luck['p99']:+.4f}")


if __name__ == '__main__':
    app.run(main)

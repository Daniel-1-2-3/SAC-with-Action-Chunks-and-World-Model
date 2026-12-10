""" The gate kill test's verdict, from the JSONs under /workspace/gate_eval.

    First verifies that every expected file exists and holds 200 episodes
    with the expected env name, noise level, seed, mode and parameter
    (margins and weights come from gate_calibration.json, never typed),
    and stops with a list of what is missing or wrong otherwise. Then
    prints, per noise level, the success of full_chunk, every_step, every
    gated margin and every distance weight with 95% bootstrap intervals
    (the paired bootstrap of analyze_noise_test.py: seeds, and episodes
    within seeds, paired across modes because all modes share reset
    seeds), each mode's switch rate, the S1 sanity line against the
    existing final_eval files, and the verdict lines fixed in the brief.

      python analyze_gate.py --gate_eval_root=/workspace/gate_eval \
        --existing_runs_root=/workspace/noise_runs
"""

import json
import pathlib
import sys

import numpy as np
from absl import app, flags

FLAGS = flags.FLAGS


def advantage_samples(chunked, single, seed_draws, episode_draws):
    """ analyze_noise_test.py's paired bootstrap, reproduced here because
        importing that module registers clashing absl flags: the same
        resampled seeds and episode indices read both matrices. """
    difference = chunked - single              # (seeds, episodes), paired
    drawn = difference[seed_draws[:, :, None],
                       episode_draws[:, None, :]]   # (B, seeds, episodes)
    return drawn.mean(axis=(1, 2))


def interval(samples):
    return (float(np.percentile(samples, 2.5)),
            float(np.percentile(samples, 97.5)))

flags.DEFINE_string('gate_eval_root', '/workspace/gate_eval',
                    'Folder with noise{S}_seed{N}/{mode}_{i}.json.')
flags.DEFINE_string('calibration_path', '',
                    'gate_calibration.json; empty = gate_eval_root/'
                    'gate_calibration.json.')
flags.DEFINE_string('existing_runs_root', '/workspace/noise_runs',
                    'Only for the S1 sanity line: the existing '
                    'final_eval_*.json files.')
flags.DEFINE_string('noise_levels', '0.00,0.10,0.20', 'Noise levels.')
flags.DEFINE_string('seeds', '1,2,3', 'Training seeds.')
flags.DEFINE_integer('expected_episodes', 200, 'Episodes per evaluation.')
flags.DEFINE_integer('bootstrap_samples', 10000, 'Bootstrap draws.')
flags.DEFINE_integer('bootstrap_seed', 0, 'Bootstrap generator seed.')


def load_file(problems, path, level, seed, mode, parameter_name,
              parameter_value):
    if not path.exists():
        problems.append(f'missing: {path}')
        return None
    with open(path) as handle:
        payload = json.load(handle)
    checks = [
        ('episodes', payload.get('episodes'), FLAGS.expected_episodes),
        ('episode list length', len(payload.get('per_episode', [])),
         FLAGS.expected_episodes),
        ('execution_sigma', float(payload.get('execution_sigma', -1)),
         float(level)),
        ('seed', payload.get('seed'), seed),
        ('mode', payload.get('mode'), mode),
    ]
    for name, got, wanted in checks:
        if got != wanted:
            problems.append(f'{path}: {name} is {got}, expected {wanted}')
    if parameter_name is not None:
        got = float(payload.get(parameter_name, float('nan')))
        if not np.isclose(got, parameter_value, rtol=0, atol=1e-9):
            problems.append(f'{path}: {parameter_name} is {got}, expected '
                            f'{parameter_value}')
    return payload


def success_matrix(payloads):
    return np.stack([[e['success'] for e in p['per_episode']]
                     for p in payloads])


def pooled_switch_rate(payloads):
    switches = sum(e['gated_switches'] for p in payloads
                   for e in p['per_episode'])
    keeps = sum(e['keep_decisions'] for p in payloads
                for e in p['per_episode'])
    return switches / max(switches + keeps, 1)


def main(_):
    root = pathlib.Path(FLAGS.gate_eval_root)
    calibration_path = FLAGS.calibration_path or str(
        root / 'gate_calibration.json')
    with open(calibration_path) as handle:
        calibration = json.load(handle)
    margins = calibration['margins']
    weights = calibration['weights']
    levels = FLAGS.noise_levels.split(',')
    seeds = [int(s) for s in FLAGS.seeds.split(',')]

    problems = []
    data = {}        # (level, label) -> list of payloads, seed order
    env_names = set()
    for level in levels:
        jobs = [('full_chunk', 'full_chunk_0.json', None, None)] \
            + [('every_step', 'every_step_0.json', None, None)] \
            + [(f'gated_{i}', f'gated_{i}.json', 'margin', m)
               for i, m in enumerate(margins)] \
            + [(f'distance_{i}', f'distance_{i}.json', 'weight', w)
               for i, w in enumerate(weights)]
        for label, name, parameter_name, parameter_value in jobs:
            payloads = []
            for seed in seeds:
                path = root / f'noise{level}_seed{seed}' / name
                payload = load_file(problems, path, level, seed,
                                    label.split('_')[0] if parameter_name
                                    else label, parameter_name,
                                    parameter_value)
                if payload is not None:
                    payloads.append(payload)
                    env_names.add(payload['env_name'])
            data[(level, label)] = payloads
    if len(env_names) > 1:
        problems.append(f'env_name differs between files: {env_names}')
    if problems:
        print('CANNOT ANALYZE; missing or wrong files:')
        for problem in problems:
            print(' -', problem)
        sys.exit(1)

    generator = np.random.default_rng(FLAGS.bootstrap_seed)
    draws = FLAGS.bootstrap_samples
    seed_draws = generator.integers(0, len(seeds),
                                    size=(draws, len(seeds)))
    episode_draws = {level: generator.integers(
        0, FLAGS.expected_episodes, size=(draws, FLAGS.expected_episodes))
        for level in levels}
    gated_labels = [f'gated_{i}' for i in range(len(margins))]
    distance_labels = [f'distance_{i}' for i in range(len(weights))]
    labels = ['full_chunk', 'every_step'] + gated_labels + distance_labels

    matrices = {key: success_matrix(payloads)
                for key, payloads in data.items()}

    def paired_difference(level, label_a, label_b):
        """ Bootstrap samples of success(label_a) - success(label_b). """
        return advantage_samples(matrices[(level, label_a)],
                                 matrices[(level, label_b)],
                                 seed_draws, episode_draws[level])

    print(f'env: {env_names.pop()} | episodes per evaluation: '
          f'{FLAGS.expected_episodes} | seeds: {seeds}')
    for level in levels:
        print(f'\nnoise {level}:')
        for label in labels:
            matrix = matrices[(level, label)]
            parameter = ''
            if label.startswith('gated_'):
                parameter = f' margin={margins[int(label.split("_")[1])]:+.6f}'
            if label.startswith('distance_'):
                parameter = f' weight={weights[int(label.split("_")[1])]:.6f}'
            # The interval is on the success mean (a paired difference with
            # a zero matrix degenerates to resampled means).
            samples = advantage_samples(
                matrix, np.zeros_like(matrix), seed_draws,
                episode_draws[level])
            low, high = interval(samples)
            print(f'  {label:<12}{parameter:<22} success {matrix.mean():.3f} '
                  f'[{low:.3f}, {high:.3f}] | switch rate '
                  f'{pooled_switch_rate(data[(level, label)]):.3f}')

    def averaged_mean(label):
        return float(np.mean([matrices[(level, label)].mean()
                              for level in levels]))

    chosen_gated = max(gated_labels, key=averaged_mean)
    chosen_margin = margins[int(chosen_gated.split('_')[1])]
    chosen_distance = max(distance_labels, key=averaged_mean)
    chosen_weight = weights[int(chosen_distance.split('_')[1])]
    print(f'\nchosen margin: {chosen_margin:+.6f} ({chosen_gated}, mean '
          f'success over levels {averaged_mean(chosen_gated):.3f})')
    print(f'chosen distance weight: {chosen_weight:.6f} ({chosen_distance}, '
          f'mean success over levels {averaged_mean(chosen_distance):.3f})')

    # S1: the new evaluator's references against the existing final
    # evaluations (same reset seeds, so paired per episode; candidates are
    # drawn differently, so exact equality is not expected).
    existing_root = pathlib.Path(FLAGS.existing_runs_root)
    print('\nS1: new evaluator vs the existing final evaluations:')
    for level in levels:
        for label, existing_name in (
                ('full_chunk', 'final_eval_full_chunk.json'),
                ('every_step', 'final_eval_every_step.json')):
            rows = []
            for seed in seeds:
                path = existing_root / f'noise{level}_chunk5_seed{seed}' \
                    / existing_name
                with open(path) as handle:
                    rows.append(json.load(handle)['episode_successes'])
            existing = np.asarray(rows, dtype=np.float64)
            samples = advantage_samples(matrices[(level, label)], existing,
                                        seed_draws, episode_draws[level])
            low, high = interval(samples)
            warning = '' if low <= 0.0 <= high else \
                '  WARNING: interval excludes 0'
            print(f'  noise {level} {label:<12} new-minus-existing '
                  f'{samples.mean():+.3f} [{low:+.3f}, {high:+.3f}]'
                  f'{warning}')

    # Verdict line 1.
    print()
    alive = True
    for level in ('0.00', '0.20'):
        baseline = max(('full_chunk', 'every_step'),
                       key=lambda label: matrices[(level, label)].mean())
        samples = paired_difference(level, chosen_gated, baseline)
        low, high = interval(samples)
        print(f'1. noise {level}: chosen margin minus {baseline} '
              f'= {samples.mean():+.3f} [{low:+.3f}, {high:+.3f}]')
        if low <= 0.0:
            alive = False
    middle_baseline = max(('full_chunk', 'every_step'),
                          key=lambda label: matrices[('0.10', label)].mean())
    middle_gap = matrices[('0.10', chosen_gated)].mean() \
        - matrices[('0.10', middle_baseline)].mean()
    print(f'1. noise 0.10: chosen margin minus {middle_baseline} mean '
          f'= {middle_gap:+.3f} (must not be below 0)')
    if middle_gap < 0.0:
        alive = False
    print(f'1. VERDICT: {"ALIVE" if alive else "DEAD"}')

    # Verdict line 2: chosen margin vs the best distance weight, averaged
    # over noise levels, paired within each level.
    per_level = [paired_difference(level, chosen_gated, chosen_distance)
                 for level in levels]
    averaged = np.mean(per_level, axis=0)
    low, high = interval(averaged)
    matters = low > 0.0
    print(f'2. chosen margin minus best distance weight, averaged over '
          f'levels = {averaged.mean():+.3f} [{low:+.3f}, {high:+.3f}] -> '
          + ('CRITIC GATE MATTERS' if matters else 'NO'))

    print('3. switch rate of the chosen margin: '
          + '  '.join(f'noise {level}: '
                      f'{pooled_switch_rate(data[(level, chosen_gated)]):.3f}'
                      for level in levels))
    print('The margin was selected on the test episodes from 5 values, so '
          'line 1 is slightly optimistic. 3 seeds.')


if __name__ == '__main__':
    app.run(main)

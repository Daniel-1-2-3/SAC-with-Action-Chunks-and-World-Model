""" Pools the gaps recorded by the calibration pass (gated, margin 0,
    record_gaps on, 50 episodes per checkpoint) over all 9 checkpoints and
    fixes the margins and weights for the test run:

      margins = [0, p50, p75, p90, p97] of the pooled gaps
      d_med   = median of the pooled chosen-candidate distances
      weights = [p50, p75, p90] of the pooled ABSOLUTE gaps, divided by
                d_med, so all three are positive (Daniel's ruling); the
                script stops if any weight is not above 0

    Also prints, as a sanity check, the switch rate each margin would have
    produced on the calibration gaps (a percentile margin of p75 should
    give about 25%). Stops if any pooled value is NaN or infinite.

      python calibrate_gate.py \
        --calibration_folder=/workspace/gate_eval/calibration \
        --out_path=/workspace/gate_eval/gate_calibration.json
"""

import glob
import json
import math
import sys

import numpy as np
from absl import app, flags

FLAGS = flags.FLAGS

flags.DEFINE_string('calibration_folder', '/workspace/gate_eval/calibration',
                    'Folder with the 9 calibration JSONs.')
flags.DEFINE_string('out_path', '/workspace/gate_eval/gate_calibration.json',
                    'Where to write the calibration.')
flags.DEFINE_integer('expected_files', 9,
                     'How many calibration JSONs must be present.')


def main(_):
    paths = sorted(glob.glob(f'{FLAGS.calibration_folder}/*.json'))
    if len(paths) != FLAGS.expected_files:
        print(f'expected {FLAGS.expected_files} calibration files in '
              f'{FLAGS.calibration_folder}, found {len(paths)}:')
        for path in paths:
            print(' ', path)
        sys.exit(1)

    gaps = []
    distances = []
    sources = []
    for path in paths:
        with open(path) as handle:
            payload = json.load(handle)
        if payload['mode'] != 'gated' or payload['margin'] != 0.0 \
                or not payload['record_gaps']:
            print(f'{path} is not a margin-0 gated calibration run '
                  f'(mode {payload["mode"]}, margin {payload["margin"]}, '
                  f'record_gaps {payload["record_gaps"]})')
            sys.exit(1)
        file_gaps = [g for e in payload['per_episode'] for g in e['gaps']]
        file_distances = [d for e in payload['per_episode']
                          for d in e['chosen_distances']]
        gaps.extend(file_gaps)
        distances.extend(file_distances)
        sources.append({'path': path, 'gaps': len(file_gaps),
                        'execution_sigma': payload['execution_sigma'],
                        'seed': payload['seed']})

    gaps = np.asarray(gaps, dtype=np.float64)
    distances = np.asarray(distances, dtype=np.float64)
    for name, values in (('gap', gaps), ('distance', distances)):
        bad = ~np.isfinite(values)
        if bad.any():
            print(f'{int(bad.sum())} {name} values are NaN or infinite; '
                  'stopping.')
            sys.exit(1)
    if len(gaps) == 0 or len(distances) == 0:
        print('no gaps or distances recorded; stopping.')
        sys.exit(1)

    percentiles = {f'p{p}': float(np.percentile(gaps, p))
                   for p in (50, 75, 90, 97)}
    margins = [0.0, percentiles['p50'], percentiles['p75'],
               percentiles['p90'], percentiles['p97']]
    d_med = float(np.median(distances))
    if d_med <= 0 or not math.isfinite(d_med):
        print(f'median distance is {d_med}; stopping.')
        sys.exit(1)
    absolute_percentiles = {f'p{p}': float(np.percentile(np.abs(gaps), p))
                            for p in (50, 75, 90)}
    weights = [absolute_percentiles['p50'] / d_med,
               absolute_percentiles['p75'] / d_med,
               absolute_percentiles['p90'] / d_med]
    if any(weight <= 0 for weight in weights):
        print(f'a weight is not above 0: {weights}; stopping.')
        sys.exit(1)
    fraction_negative_gaps = float((gaps < 0).mean())
    switch_rates = [float((gaps > margin).mean()) for margin in margins]

    calibration = {
        'margins': margins,
        'weights': weights,
        'd_med': d_med,
        'gap_percentiles': percentiles,
        'absolute_gap_percentiles': absolute_percentiles,
        'fraction_negative_gaps': fraction_negative_gaps,
        'pooled_gaps': len(gaps),
        'pooled_distances': len(distances),
        'switch_rate_per_margin': switch_rates,
        'sources': sources,
    }
    with open(FLAGS.out_path, 'w') as handle:
        json.dump(calibration, handle, indent=2)
    print(f'pooled gaps: {len(gaps)} | pooled distances: {len(distances)}')
    print(f'margins: {margins}')
    print(f'd_med: {d_med}')
    print(f'weights: {weights}')
    print(f'fraction_negative_gaps: {fraction_negative_gaps:.3f}')
    for margin, rate in zip(margins, switch_rates):
        print(f'  margin {margin:+.6f} -> calibration switch rate '
              f'{rate:.3f}')
    print(f'Saved: {FLAGS.out_path}')


if __name__ == '__main__':
    app.run(main)

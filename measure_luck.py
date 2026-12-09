""" How lucky is the recorded data? For sampled five-step windows, restore
    the recorded start state, replay the five recorded COMMANDED actions
    open loop with fresh execution noise, and compare what happened:

      reward luck    = recorded discounted reward over the window
                       - average replayed discounted reward
      end-state luck = average distance between the recorded end positions
                       and the replayed end positions (cubes and end
                       effector reported separately)

    Positive reward luck means the scripted policy's reactions made the
    recorded window look better than the same actions do open loop -- the
    bias source the chunked critic inherits. Rewards follow OGBench's own
    relabelling convention on both sides: relabel_dataset computes
    rewards[t] from qpos[t], the state BEFORE action t (the environment's
    live step reward would be one state later), so the replayed side
    applies the same rule -- cubes within 4 cm of their mocap targets --
    to the replayed pre-action states.

    When the dataset folder holds the targets sidecar that
    collect_noisy_data.py writes, DIRECTIONAL luck is reported too:

      directional luck = distance(replayed end state, the policy's target
                         at the window's end)
                       - distance(recorded end state, that target)

    for the end effector (against the plan waypoint) and for the one cube
    the oracle was moving (against its destination; only windows where
    that cube stays the same through the window). Positive means the
    recorded data ends closer to where the policy was steering than the
    same actions do open loop -- the direction of the bias, where the
    plain end-state distance only measures spread.

    At --execution_sigma=0 the replays are deterministic and this doubles
    as check S1: positions replay within a small floor, and rewards replay
    exactly EXCEPT where a cube sits within that floor of the 4 cm success
    boundary, which can flip its placed test (counted in the output). The
    floor is not zero because the environment's controller reads the
    effector pose as the last physics substep left it (one substep stale),
    while set_state recomputes it fresh; the intermediate substep state is
    not in the dataset, so it cannot be restored. Measured floor: under a
    millimetre over five steps.

      python measure_luck.py --dataset_folder=DIR \
        --env_name=cube-double-play-singletask-v0 --execution_sigma=0.1
"""

import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import json

import mujoco
import numpy as np
import ogbench
from absl import app, flags

from helpers.execution_noise import ExecutionNoiseWrapper

FLAGS = flags.FLAGS

flags.DEFINE_string('dataset_folder', None,
                    'Folder holding the recollected dataset '
                    '({dataset}.npz and {dataset}-val.npz).')
flags.DEFINE_string('env_name', 'cube-double-play-singletask-v0',
                    'Single-task environment name; its task defines the '
                    'relabelled rewards.')
flags.DEFINE_float('execution_sigma', 0.0,
                   'Execution noise for the replays; use the level the '
                   'dataset was collected at.')
flags.DEFINE_integer('seed', 0, 'Seed for window sampling and replay noise.')
flags.DEFINE_integer('num_windows', 2000, 'Windows to sample.')
flags.DEFINE_integer('num_replays', 16, 'Open-loop replays per window.')
flags.DEFINE_integer('window_length', 5, 'Window length in steps.')
flags.DEFINE_float('gamma', 0.99, 'Discount inside the window '
                   '(configs.yaml chunk.gamma).')
flags.DEFINE_float('cube_move_threshold', 0.005,
                   'A window "moves a cube" when some cube travels more '
                   'than this many metres between its start and end state.')
flags.DEFINE_string('output_path', '',
                    'Where to write the JSON ('' = dataset_folder/luck.json).')
flags.DEFINE_integer('execution_noise_seed_offset', 20261,
                     'Added to --seed to seed the replay noise generator.')


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        'mean': float(values.mean()),
        'p50': float(np.percentile(values, 50)),
        'p90': float(np.percentile(values, 90)),
        'p99': float(np.percentile(values, 99)),
    }


def main(_):
    from helpers.ogbench_methods import OGBenchMethods
    train_path, _ = OGBenchMethods.ensure_datasets(
        FLAGS.env_name, FLAGS.dataset_folder)
    environment = ogbench.make_env_and_datasets(FLAGS.env_name, env_only=True)
    train, _ = ogbench.make_env_and_datasets(
        FLAGS.env_name, dataset_path=train_path, add_info=True,
        dataset_only=True, cur_env=environment)

    inner = environment.unwrapped
    length = FLAGS.window_length
    gamma = FLAGS.gamma
    discounts = gamma ** np.arange(length)
    num_cubes = inner._num_cubes
    cube_slices = [slice(int(inner._model.joint(f'object_joint_{c}').qposadr[0]),
                         int(inner._model.joint(f'object_joint_{c}').qposadr[0]) + 3)
                   for c in range(num_cubes)]

    # Valid starts: the window's transitions and its end state stay inside
    # one episode (no terminal among positions start .. start+length-1, and
    # the end state start+length is a recorded in-episode state).
    terminals = train['terminals']
    total = len(terminals)
    window_ok = np.ones(total, dtype=bool)
    window_ok[total - length:] = False
    for offset in range(length):
        window_ok[:total - offset] &= (terminals[offset:] == 0)
    candidates = np.flatnonzero(window_ok[:total - length])
    sampling = np.random.default_rng(FLAGS.seed)
    starts = sampling.choice(candidates,
                             min(FLAGS.num_windows, len(candidates)),
                             replace=False)

    replay_env = ExecutionNoiseWrapper(
        inner, FLAGS.execution_sigma,
        FLAGS.seed + FLAGS.execution_noise_seed_offset)
    replay_env.reset(seed=FLAGS.seed)
    # The task's fixed cube targets, set by the reset; relabel_dataset reads
    # the same mocap positions.
    target_cube_xyzs = inner._data.mocap_pos.copy()

    def relabel_rule_reward():
        """ OGBench relabel_utils for cube tasks, on the live state:
            (number of cubes within 4 cm of their targets) - num_cubes. """
        cubes = np.stack([inner._data.qpos[s][:3] for s in cube_slices])
        placed = np.linalg.norm(target_cube_xyzs - cubes, axis=-1) <= 0.04
        return float(placed.sum() - num_cubes)

    def positions():
        mujoco.mj_forward(inner._model, inner._data)
        cubes = np.stack([inner._data.qpos[s].copy() for s in cube_slices])
        effector = inner._data.site_xpos[inner._pinch_site_id].copy()
        return cubes, effector

    # The sidecar written by collect_noisy_data.py: the scripted policy's
    # targets per pre-step state. load_dataset drops the last row of each
    # episode, so the same mask aligns the sidecar to the loaded arrays.
    targets_path = train_path.replace('.npz', '-targets.npz')
    sidecar = None
    if os.path.exists(targets_path):
        raw_terminals = np.load(train_path)['terminals']
        keep = ~raw_terminals.astype(bool)
        with np.load(targets_path) as sidecar_file:
            sidecar = {key: sidecar_file[key][keep] for key in sidecar_file}
    else:
        print(f'no sidecar at {targets_path}: directional luck skipped')

    qpos = train['qpos'].astype(np.float64)
    qvel = train['qvel'].astype(np.float64)
    rows = []
    for start in starts:
        recorded_reward = float(
            (discounts * train['rewards'][start:start + length]).sum())
        inner.set_state(qpos[start + length], qvel[start + length])
        recorded_cubes, recorded_effector = positions()
        start_cubes = np.stack([qpos[start][s] for s in cube_slices])
        cube_moved = bool(np.linalg.norm(
            recorded_cubes - start_cubes, axis=1).max()
            > FLAGS.cube_move_threshold)

        # Directional luck inputs: the targets prevailing at the window's
        # end state. The cube part uses the one cube the oracle was moving
        # and only when that stays the same cube through the window.
        effector_target = None
        moving_block = None
        destination = None
        if sidecar is not None:
            effector_target = sidecar['effector_target'][start + length]
            if not np.isfinite(effector_target).all():
                effector_target = None
            window_blocks = sidecar['target_block'][start:start + length + 1]
            if (window_blocks == window_blocks[0]).all():
                moving_block = int(window_blocks[0])
                destination = \
                    sidecar['target_block_destination'][start + length]

        replayed_rewards, cube_distances, effector_distances = [], [], []
        effector_target_distances, block_destination_distances = [], []
        for _ in range(FLAGS.num_replays):
            inner.set_state(qpos[start], qvel[start])
            reward_sum = 0.0
            for k in range(length):
                reward_sum += discounts[k] * relabel_rule_reward()
                replay_env.step(train['actions'][start + k])
            replayed_cubes, replayed_effector = positions()
            replayed_rewards.append(reward_sum)
            cube_distances.append(float(np.linalg.norm(
                replayed_cubes - recorded_cubes, axis=1).mean()))
            effector_distances.append(float(np.linalg.norm(
                replayed_effector - recorded_effector)))
            if effector_target is not None:
                effector_target_distances.append(float(np.linalg.norm(
                    replayed_effector - effector_target)))
            if moving_block is not None:
                block_destination_distances.append(float(np.linalg.norm(
                    replayed_cubes[moving_block] - destination)))
        directional_effector = None
        if effector_target is not None:
            directional_effector = float(
                np.mean(effector_target_distances)
                - np.linalg.norm(recorded_effector - effector_target))
        directional_cube = None
        if moving_block is not None:
            directional_cube = float(
                np.mean(block_destination_distances)
                - np.linalg.norm(recorded_cubes[moving_block] - destination))
        rows.append({
            'reward_luck': recorded_reward - float(np.mean(replayed_rewards)),
            'end_state_luck_cubes': float(np.mean(cube_distances)),
            'end_state_luck_effector': float(np.mean(effector_distances)),
            'directional_luck_effector': directional_effector,
            'directional_luck_moving_cube': directional_cube,
            'cube_moved': cube_moved,
        })
    environment.close()

    def block(selected):
        out = {
            'count': len(selected),
            'reward_luck': summarize([r['reward_luck'] for r in selected]),
            'end_state_luck_cubes_m': summarize(
                [r['end_state_luck_cubes'] for r in selected]),
            'end_state_luck_effector_m': summarize(
                [r['end_state_luck_effector'] for r in selected]),
        }
        for key in ('directional_luck_effector',
                    'directional_luck_moving_cube'):
            values = [r[key] for r in selected if r[key] is not None]
            if values:
                out[f'{key}_m'] = summarize(values)
                out[f'{key}_m']['count'] = len(values)
        return out

    moving = [r for r in rows if r['cube_moved']]
    result = {
        'dataset_folder': FLAGS.dataset_folder,
        'env_name': FLAGS.env_name,
        'execution_sigma': FLAGS.execution_sigma,
        'num_replays': FLAGS.num_replays,
        'window_length': length,
        'gamma': gamma,
        'all_windows': block(rows),
        'cube_moving_windows': block(moving) if moving else {'count': 0},
    }
    if FLAGS.execution_sigma == 0.0:
        # S1: deterministic replays must reproduce the recorded data.
        result['s1_exact_replay'] = {
            'reward_luck_max_abs': float(
                np.abs([r['reward_luck'] for r in rows]).max()),
            # A nonzero here is a cube sitting within the replay floor of
            # the 4 cm success boundary, not randomness: the floor can
            # flip the placed/not-placed test for that cube.
            'windows_with_nonzero_reward_luck': int(sum(
                1 for r in rows if r['reward_luck'] != 0.0)),
            'end_state_floor_cubes_max_m': float(
                np.max([r['end_state_luck_cubes'] for r in rows])),
            'end_state_floor_effector_max_m': float(
                np.max([r['end_state_luck_effector'] for r in rows])),
        }

    output_path = FLAGS.output_path or os.path.join(
        FLAGS.dataset_folder, 'luck.json')
    with open(output_path, 'w') as handle:
        json.dump(result, handle, indent=2)

    def line(name, s):
        return (f'  {name:<26} mean {s["mean"]:+.4f}  p50 {s["p50"]:+.4f}  '
                f'p90 {s["p90"]:+.4f}  p99 {s["p99"]:+.4f}')
    for label, selected in [('all windows', rows),
                            ('cube-moving windows', moving)]:
        print(f'{label} ({len(selected)}):')
        if selected:
            print(line('reward luck', summarize(
                [r['reward_luck'] for r in selected])))
            print(line('end-state luck cubes [m]', summarize(
                [r['end_state_luck_cubes'] for r in selected])))
            print(line('end-state luck effector [m]', summarize(
                [r['end_state_luck_effector'] for r in selected])))
            for key, name in (
                    ('directional_luck_effector',
                     'directional effector [m]'),
                    ('directional_luck_moving_cube',
                     'directional moving cube [m]')):
                values = [r[key] for r in selected if r[key] is not None]
                if values:
                    print(line(f'{name} ({len(values)})', summarize(values)))
    if 's1_exact_replay' in result:
        print('S1:', result['s1_exact_replay'])
    print(f'Saved: {output_path}')


if __name__ == '__main__':
    app.run(main)

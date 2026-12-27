""" How often a cube dataset shows 0, 1, 2, ... cubes in place for a task.

    Usage: python -m jax_engine.checks.data_coverage ENV DATASET_DIR """

import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import pathlib
import sys

import numpy as np

from jax_engine.checks.stuck_test import CUBE0, CUBE_DIM


def in_place(obs, goals):
    return sum((np.linalg.norm(
        obs[:, CUBE0 + CUBE_DIM * i:CUBE0 + CUBE_DIM * i + 3] / 10.0
        + np.array([0.425, 0.0, 0.0]) - g, axis=1) <= 0.04).astype(int)
        for i, g in enumerate(goals))


def task_goals(env_name):
    import ogbench
    env = ogbench.make_env_and_datasets(env_name, env_only=True)
    env.reset()
    goals = np.asarray(env.unwrapped.cur_task_info['goal_xyzs'])
    env.close()
    return goals


def main(env_name, folder):
    goals = task_goals(env_name)
    N = len(goals)
    steps, eps = np.zeros(N + 1), np.zeros(N + 1)
    for f in sorted(pathlib.Path(folder).glob('*[0-9].npz')):
        with np.load(f) as d:
            obs, end = d['observations'], d['terminals'].astype(bool)
        k = in_place(obs, goals)
        steps += np.bincount(k, minlength=N + 1)
        start = np.r_[0, np.flatnonzero(end)[:-1] + 1]
        eps += np.bincount(np.maximum.reduceat(k, start), minlength=N + 1)
    for c in range(N + 1):
        print(f'{c} cubes in place: {100 * steps[c] / steps.sum():9.5f}% of '
              f'steps, most reached in {int(eps[c])} of {int(eps.sum())} '
              'episodes')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

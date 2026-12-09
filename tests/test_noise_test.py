""" Unit tests for the noise test: the execution noise wrapper (N1-N4) and,
    further down, the dataset / luck / chunk-length-1 / every-step /
    analysis checks. CPU, seconds each.

    N2's run-level half (a noise-0 training run with the wrapper present is
    bit-identical to one without it) is the C1 comparison in the report: the
    baseline runs were taken before the wrapper existed and the rerun with
    defaults must match them. The unit test here proves the stream
    isolation that makes that hold. """

import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import gymnasium
import numpy as np
import torch

from helpers.execution_noise import ExecutionNoiseWrapper

ENV_NAME = 'cube-double-play-singletask-v0'


def make_raw_environment():
    import ogbench
    return ogbench.make_env_and_datasets(ENV_NAME, env_only=True)


def rollout_observations(env, steps=500):
    observations = []
    obs, _info = env.reset(seed=7)
    observations.append(np.asarray(obs))
    action_generator = np.random.default_rng(3)
    for _ in range(steps):
        action = action_generator.uniform(
            -1.0, 1.0, env.action_space.shape).astype(np.float32)
        obs, _reward, terminated, truncated, _info = env.step(action)
        observations.append(np.asarray(obs))
        if terminated or truncated:
            obs, _info = env.reset()
            observations.append(np.asarray(obs))
    env.close()
    return np.stack(observations)


# ------------------------------------------------------------------- N1

def test_n1_sigma_zero_is_exact_pass_through():
    raw = rollout_observations(make_raw_environment())
    wrapped = rollout_observations(
        ExecutionNoiseWrapper(make_raw_environment(), 0.0, 12345))
    assert raw.shape == wrapped.shape
    assert (raw == wrapped).all()


# ------------------------------------------------------------------- N2

def test_n2_wrapper_consumes_no_other_random_stream():
    """ Stepping with noise on advances ONLY the wrapper's own generator:
        numpy's global state, torch's state and the environment's own
        np_random end up exactly where they end up with noise off. """
    def stream_states_after(sigma):
        np.random.seed(11)
        torch.manual_seed(11)
        env = ExecutionNoiseWrapper(make_raw_environment(), sigma, 999)
        _obs, _info = env.reset(seed=5)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        for _ in range(50):
            env.step(action)
        numpy_state = np.random.get_state()[1].copy()
        torch_state = torch.get_rng_state().clone()
        environment_state = env.unwrapped.np_random.bit_generator.state
        env.close()
        return numpy_state, torch_state, environment_state

    with_noise = stream_states_after(0.3)
    without_noise = stream_states_after(0.0)
    assert (with_noise[0] == without_noise[0]).all()
    assert torch.equal(with_noise[1], without_noise[1])
    assert with_noise[2] == without_noise[2]


def test_n2_same_seed_same_noise_stream():
    """ The wrapper is deterministic in its own seed. """
    def executed_actions(noise_seed):
        env = ExecutionNoiseWrapper(make_raw_environment(), 0.3, noise_seed)
        _obs, _info = env.reset(seed=5)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        executed = []
        for _ in range(20):
            _obs, _reward, _terminated, _truncated, info = env.step(action)
            executed.append(info['executed_action'])
        env.close()
        return np.stack(executed)

    assert (executed_actions(42) == executed_actions(42)).all()
    assert not (executed_actions(42) == executed_actions(43)).all()


# ------------------------------------------------------------------- N3

def collect_window(sigma, steps=5):
    """ A short window from a data-collection environment under execution
        noise: commanded actions, start state, recorded next observations. """
    env = gymnasium.make('cube-double-v0', terminate_at_goal=False,
                         mode='data_collection', max_episode_steps=50)
    env = ExecutionNoiseWrapper(env, sigma, 777)
    obs, info = env.reset(seed=21)
    start_qpos = info['prev_qpos'].copy() if 'prev_qpos' in info else None
    commanded, recorded_next, infos = [], [], []
    action_generator = np.random.default_rng(9)
    for index in range(steps):
        action = action_generator.uniform(
            -0.3, 0.3, env.action_space.shape).astype(np.float32)
        obs, _reward, _terminated, _truncated, step_info = env.step(action)
        if index == 0:
            start_qpos = step_info['prev_qpos'].copy()
            start_qvel = step_info['prev_qvel'].copy()
        commanded.append(action)
        recorded_next.append(np.asarray(obs).copy())
        infos.append(step_info)
    env.close()
    return (np.stack(commanded), np.stack(recorded_next),
            start_qpos, start_qvel, infos)


def replay_window(commanded, start_qpos, start_qvel):
    """ Replay commanded actions open loop with noise OFF from the stored
        start state; returns the observations after each action. """
    env = gymnasium.make('cube-double-v0', terminate_at_goal=False,
                         mode='data_collection', max_episode_steps=50)
    env.reset(seed=1234)
    env.unwrapped.set_state(start_qpos, start_qvel)
    observations = []
    for action in commanded:
        obs, _reward, _terminated, _truncated, _info = env.unwrapped.step(action)
        observations.append(np.asarray(obs).copy())
    env.close()
    return np.stack(observations)


def test_n3_commanded_recorded_executed_differs():
    commanded, recorded_next, start_qpos, start_qvel, infos = \
        collect_window(sigma=0.3)
    for action, info in zip(commanded, infos):
        executed = info['executed_action']
        assert not np.allclose(executed, action)
        assert (executed >= -1.0 - 1e-12).all()
        assert (executed <= 1.0 + 1e-12).all()
    # Replaying the COMMANDED actions without noise must not reproduce the
    # recorded next states: what was recorded is not what was executed.
    replayed = replay_window(commanded, start_qpos, start_qvel)
    assert np.abs(replayed - recorded_next).max() > 1e-4


def test_n3_noise_zero_replay_reproduces():
    commanded, recorded_next, start_qpos, start_qvel, infos = \
        collect_window(sigma=0.0)
    for action, info in zip(commanded, infos):
        assert np.allclose(info['executed_action'], action)
    replayed = replay_window(commanded, start_qpos, start_qvel)
    assert np.abs(replayed - recorded_next).max() < 1e-6


# ------------------------------------------------------------------- N4

def test_n4_old_engine_build_env_is_wrapped():
    import elements

    from sac_chunked.experiment import build_env
    general = elements.Config({'env_name': ENV_NAME, 'seed_from_offline': False,
                               'dataset_path': None})
    noise = elements.Config({'execution_sigma': 0.4, 'seed_offset': 20261})
    env, dataset = build_env(general, noise, seed=0)
    assert isinstance(env, ExecutionNoiseWrapper)
    assert dataset is None
    _obs, _info = env.reset(seed=3)
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    _obs, _reward, _terminated, _truncated, info = env.step(action)
    assert not np.allclose(info['executed_action'], action)
    env.close()


def test_n4_fast_engine_pools_apply_noise():
    from fast.envs import EnvironmentWorkers

    def first_observations(sigma):
        # The worker loads the dataset file alongside the environment, so
        # this uses the task whose dataset the machine already caches.
        pool = EnvironmentWorkers('cube-triple-play-singletask-v0', 1,
                                  sigma, [321], None)
        observations = pool.reset(seeds=[5])
        action = np.full((1,) + pool.action_shape, 0.5, dtype=np.float32)
        for _ in range(10):
            observations, _rewards, _terminateds, _truncateds, _successes = \
                pool.step([0], action)
        pool.close()
        return observations

    without_noise = first_observations(0.0)
    with_noise = first_observations(0.5)
    assert not np.allclose(without_noise, with_noise)


# -------------------------------------------------------------- D1 and S1

import json
import pathlib
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(scope='session')
def micro_dataset(tmp_path_factory):
    """ A micro recollection at noise 0 through collect_noisy_data.py
        itself: 10 train episodes + 1 validation episode of 61 steps. """
    folder = tmp_path_factory.mktemp('micro_sigma0')
    subprocess.run(
        [sys.executable, str(REPO / 'collect_noisy_data.py'),
         '--env_name=cube-double-v0',
         f'--save_path={folder}/cube-double-play-v0.npz',
         '--num_episodes=10', '--max_episode_steps=61',
         '--dataset_type=play', '--execution_sigma=0.0'],
        check=True, cwd=REPO, capture_output=True)
    return folder


def test_d1_recollected_dataset_structure(micro_dataset):
    """ D1. The official cube-double file is unreachable from this machine
        (the network does not allow rail.eecs.berkeley.edu), so the cached
        official cube-triple file provides the field and dtype reference --
        the generation script treats every cube task identically -- and the
        size rules come from the generation command itself. """
    import ogbench
    ours = np.load(micro_dataset / 'cube-double-play-v0.npz')
    official_path = os.path.expanduser(
        '~/.ogbench/data/cube-triple-play-v0.npz')
    if os.path.exists(official_path):
        official = np.load(official_path)
        assert sorted(ours.keys()) == sorted(official.keys())
        for key in ours:
            assert ours[key].dtype == official[key].dtype, key

    episodes, steps = 10, 61
    assert ours['observations'].shape[0] == episodes * steps
    assert ours['actions'].shape == (episodes * steps, 5)
    terminals = ours['terminals']
    assert terminals.sum() == episodes
    assert (np.flatnonzero(terminals) == np.arange(1, episodes + 1) * steps - 1).all()

    environment = ogbench.make_env_and_datasets(
        'cube-double-play-singletask-v0', env_only=True)
    assert ours['observations'].shape[1] == environment.observation_space.shape[0]
    assert ours['qpos'].shape == (episodes * steps, environment.unwrapped._model.nq)
    assert ours['qvel'].shape == (episodes * steps, environment.unwrapped._model.nv)

    # The relabelled rewards follow OGBench's own rule: (cubes within 4 cm
    # of their targets) - num_cubes from the pre-action state, and the mask
    # marks full success as absorbing.
    train, _ = ogbench.make_env_and_datasets(
        'cube-double-play-singletask-v0',
        dataset_path=str(micro_dataset / 'cube-double-play-v0.npz'),
        add_info=True, dataset_only=True, cur_env=environment)
    inner = environment.unwrapped
    environment.reset()
    targets = inner._data.mocap_pos.copy()
    num_cubes = inner._num_cubes
    cubes = np.stack([train['qpos'][:, 14 + 7 * c: 14 + 7 * c + 3]
                      for c in range(num_cubes)], axis=1)
    placed = np.linalg.norm(targets - cubes, axis=-1) <= 0.04
    assert np.array_equal(train['rewards'],
                          (placed.sum(axis=-1) - num_cubes).astype(np.float32))
    assert np.array_equal(train['masks'],
                          (1.0 - placed.all(axis=-1)).astype(np.float32))
    environment.close()


def test_s1_exact_replay_at_noise_zero(micro_dataset):
    """ S1 through measure_luck.py itself: at noise 0 every replayed window
        reproduces the recorded rewards exactly; end positions sit within
        the small floor that one-substep-stale controller kinematics leave
        (found and documented in the report -- the intermediate substep
        state is not recorded, so it cannot be restored). """
    subprocess.run(
        [sys.executable, str(REPO / 'measure_luck.py'),
         f'--dataset_folder={micro_dataset}',
         '--env_name=cube-double-play-singletask-v0',
         '--execution_sigma=0.0', '--num_windows=40', '--num_replays=2'],
        check=True, cwd=REPO, capture_output=True)
    with open(micro_dataset / 'luck.json') as handle:
        result = json.load(handle)
    s1 = result['s1_exact_replay']
    assert s1['reward_luck_max_abs'] == 0.0
    assert s1['end_state_floor_cubes_max_m'] < 0.002
    assert s1['end_state_floor_effector_max_m'] < 0.002

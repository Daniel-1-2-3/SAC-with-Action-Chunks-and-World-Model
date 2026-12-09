""" Check V2: with a fixed scripted policy and the same environment seeds,
    one seed's transitions collected through the fast engine's path
    (worker process environment + GPU replay, the loop's exact collection
    rules) equal the old loop's transitions step for step -- including an
    episode boundary and the reset after it. """

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pytest
import torch

from helpers.ogbench_methods import OGBenchMethods
from fast.envs import EnvironmentWorkers
from fast.replay import FastChunkReplay

ENV_NAME = 'cube-triple-play-singletask-task4-v0'
CL = 5
ENV_ACTION_LOW = -1.0
ENV_ACTION_HIGH = 1.0
STEPS = 2100                      # crosses the 1000-step truncation twice


def scripted_chunk(decision_index, action_dim):
    """ A deterministic, slightly wiggly policy. """
    base = np.sin(0.37 * decision_index + np.arange(CL * action_dim))
    return (0.4 * base).astype(np.float32).reshape(CL, action_dim)


def collect_old(num_steps):
    env, _, _ = OGBenchMethods.load_ogbench(ENV_NAME)
    action_dim = env.action_space.shape[0]
    env.action_space.seed(0)
    obs, info = env.reset(seed=0)
    chunk, chunk_pos, decisions = None, CL, 0
    transitions = []
    for _ in range(num_steps):
        state = np.asarray(obs, dtype=np.float32).reshape(-1)
        if chunk_pos >= CL:
            chunk = scripted_chunk(decisions, action_dim)
            decisions += 1
            chunk_pos = 0
        action = chunk[chunk_pos]
        chunk_pos += 1
        env_action = ENV_ACTION_LOW + (action + 1.0) * 0.5 \
            * (ENV_ACTION_HIGH - ENV_ACTION_LOW)
        next_obs, reward, terminated, truncated, info = env.step(env_action)
        transitions.append((state, action.copy(), float(reward),
                            np.asarray(next_obs, dtype=np.float32),
                            bool(terminated), bool(truncated)))
        obs = next_obs
        if terminated or truncated:
            obs, info = env.reset()
            chunk_pos = CL
    env.close()
    return transitions, action_dim


def collect_fast(num_steps, action_dim):
    pool = EnvironmentWorkers(ENV_NAME, 1, 0.0, [0], None)
    pool.seed_action_spaces([0])
    replay = FastChunkReplay(1, pool.observation_shape[0], action_dim, CL,
                             torch.device('cpu'), capacity=num_steps + 10)
    observations = pool.reset(seeds=[0])
    chunk_positions = np.full(1, CL)
    chunk_buffers = np.zeros((1, CL, action_dim), dtype=np.float32)
    decisions = 0
    for _ in range(num_steps):
        states = observations.astype(np.float32)
        if chunk_positions[0] >= CL:
            chunk_buffers[0] = scripted_chunk(decisions, action_dim)
            decisions += 1
            chunk_positions[0] = 0
        actions = chunk_buffers[:, chunk_positions[0]]
        chunk_positions += 1
        env_actions = ENV_ACTION_LOW + (actions + 1.0) * 0.5 \
            * (ENV_ACTION_HIGH - ENV_ACTION_LOW)
        next_obs, rewards, terminated, truncated, _ = pool.step([0], env_actions)
        replay.add(states, actions, rewards, next_obs, terminated, truncated)
        observations = next_obs
        if terminated[0] or truncated[0]:
            observations = pool.reset([0])
            chunk_positions[0] = CL
    pool.close()
    return replay


def test_v2_collection_matches_old_loop_step_for_step():
    old_transitions, action_dim = collect_old(STEPS)
    replay = collect_fast(STEPS, action_dim)
    # the fast buffer holds the stream in its (empty-offline) online region
    for t, (state, action, reward, next_obs, terminated, truncated) in \
            enumerate(old_transitions):
        row = lambda field: replay._online[field][0, t].numpy()
        assert np.array_equal(row('obs'), state), f'step {t}: observation differs'
        assert np.array_equal(row('action'), action), f'step {t}: action differs'
        assert row('reward')[0] == np.float32(reward), f'step {t}: reward differs'
        assert np.array_equal(row('next_obs'), next_obs), f'step {t}: next observation differs'
        assert row('mask')[0] == (0.0 if terminated else 1.0), f'step {t}: mask differs'
        assert row('terminal')[0] == (1.0 if (terminated or truncated) else 0.0), \
            f'step {t}: terminal differs'
    # the boundary really happened
    terminals = replay._online['terminal'][0, :STEPS, 0].numpy()
    assert terminals.sum() >= 2, 'no episode boundary was crossed'

""" Checks G1-G6 of the critic-gated switching kill test. CPU, a tiny
    randomly initialised agent and short seeded episodes: these test the
    code, not the idea. """

import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import math

import numpy as np
import torch

from helpers.execution_noise import ExecutionNoiseWrapper
from sac_chunked.evaluation_gated import (
    NUM_CANDIDATES,
    build_continuations,
    flat_to_slots,
    run_gated_episodes,
    slots_to_flat,
)
from sac_chunked.sac_chunk_agent import ChunkAgent

ENV_NAME = 'cube-double-play-singletask-task5-v0'
CHUNK_LEN = 5
ACTION_DIM = 5
EPISODE_STEPS = 40
RESET_SEEDS = [11, 12, 13]
CANDIDATE_SEED_BASE = 90001


class ActionRecorder:
    """ Test-only: records every action handed to env.step. """

    def __init__(self, env):
        self.env = env
        self.actions = []

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, action):
        self.actions.append(np.array(action, copy=True))
        return self.env.step(action)


def make_environment(sigma):
    import ogbench
    env = ogbench.make_env_and_datasets(ENV_NAME, env_only=True,
                                        max_episode_steps=EPISODE_STEPS)
    return ActionRecorder(ExecutionNoiseWrapper(env, sigma, 4242))


def make_policy(obs_dim):
    torch.manual_seed(3)
    return ChunkAgent(repr_dim=obs_dim, action_dim=ACTION_DIM,
                      chunk_len=CHUNK_LEN, device=torch.device('cpu'),
                      lr=3e-4, hidden_dim=32, num_layers=2,
                      critic_target_tau=0.005, ensemble=2, alpha=1.0,
                      flow_steps=4, q_agg='mean', compile_nets=False)


def rollout(mode, sigma, margin=0.0, weight=0.0, episodes=3):
    env = make_environment(sigma)
    policy = make_policy(env.observation_space.shape[0])
    results = run_gated_episodes(env, policy, mode, episodes,
                                 RESET_SEEDS[:episodes],
                                 CANDIDATE_SEED_BASE, margin=margin,
                                 weight=weight)
    actions = [a.copy() for a in env.actions]
    env.env.close()
    return actions, results


def assert_same_actions(actions_a, actions_b):
    assert len(actions_a) == len(actions_b)
    for a, b in zip(actions_a, actions_b):
        assert np.array_equal(a, b)


# ------------------------------------------------------------------- G1

def test_g1_margin_infinity_equals_full_chunk():
    for sigma in (0.0, 0.2):
        reference, _ = rollout('full_chunk', sigma)
        gated, _ = rollout('gated', sigma, margin=math.inf)
        assert_same_actions(reference, gated)


# ------------------------------------------------------------------- G2

def test_g2_margin_minus_infinity_equals_every_step():
    for sigma in (0.0, 0.2):
        reference, _ = rollout('every_step', sigma)
        gated, _ = rollout('gated', sigma, margin=-math.inf)
        assert_same_actions(reference, gated)


# ------------------------------------------------------------------- G3

def test_g3_weight_zero_equals_every_step():
    reference, _ = rollout('every_step', 0.2)
    distance, _ = rollout('distance', 0.2, weight=0.0)
    assert_same_actions(reference, distance)


# ------------------------------------------------------------------- G4

def test_g4_continuations_and_chunk_layout():
    plan = torch.zeros(CHUNK_LEN, ACTION_DIM)
    for j in range(CHUNK_LEN):
        for m in range(ACTION_DIM):
            plan[j, m] = 100 * j + m
    candidates = torch.zeros(NUM_CANDIDATES, CHUNK_LEN, ACTION_DIM)
    for i in range(NUM_CANDIDATES):
        for j in range(CHUNK_LEN):
            for m in range(ACTION_DIM):
                candidates[i, j, m] = 1000 + 10000 * i + 100 * j + m

    for executed in range(1, CHUNK_LEN):
        continuations = build_continuations(plan, candidates, executed)
        assert continuations.shape == (NUM_CANDIDATES, CHUNK_LEN, ACTION_DIM)
        for i in range(NUM_CANDIDATES):
            for j in range(CHUNK_LEN):
                if j <= CHUNK_LEN - 1 - executed:
                    expected = plan[executed + j]
                else:
                    expected = candidates[i, j]
                assert torch.equal(continuations[i, j], expected), \
                    (executed, i, j)

    # Round trip, and the slot-major layout the critic was trained on:
    # sac_chunked/replay.py sample_chunks flattens training chunks as
    # action[window].reshape(batch, chunk_len * action_dim), and
    # ChunkAgent.act reshapes sample_chunk output with
    # .reshape(chunk_len, action_dim) -- slot 0's action_dim numbers come
    # first in the flat vector.
    flat = torch.arange(NUM_CANDIDATES * CHUNK_LEN * ACTION_DIM,
                        dtype=torch.float32).reshape(NUM_CANDIDATES, -1)
    slots = flat_to_slots(flat, CHUNK_LEN, ACTION_DIM)
    assert torch.equal(slots_to_flat(slots), flat)
    for j in range(CHUNK_LEN):
        for m in range(ACTION_DIM):
            assert slots[0, j, m] == flat[0, j * ACTION_DIM + m]
    reference_layout = flat[0].reshape(CHUNK_LEN, ACTION_DIM)
    assert torch.equal(slots[0], reference_layout)


# ------------------------------------------------------------------- G5

def test_g5_switch_counts():
    _, plus_results = rollout('gated', 0.2, margin=math.inf, episodes=2)
    for episode in plus_results:
        assert episode['gated_switches'] == 0
        assert episode['forced_switches'] == \
            math.ceil(episode['length'] / CHUNK_LEN)
    _, minus_results = rollout('gated', 0.2, margin=-math.inf, episodes=2)
    for episode in minus_results:
        assert episode['keep_decisions'] == 0


# ------------------------------------------------------------------- G6

def test_g6_full_chunk_matches_old_evaluator():
    """ The old eval_chunk_in_env, given the SAME candidate draw through a
        test-only selector subclass, must execute exactly the actions the
        new evaluator's full_chunk executes. The subclass only replaces
        where the candidate noise comes from; scoring and argmax are the
        parent's semantics. """
    from sac_chunked.evaluation_chunk import eval_chunk_in_env
    from wm.chunk_selector import ChunkSelector

    class SeededCandidateSelector(ChunkSelector):
        def __init__(self, policy, episode_index):
            super().__init__(None, policy, ACTION_DIM, CHUNK_LEN,
                             NUM_CANDIDATES, 0.99, torch.device('cpu'))
            self.episode_index = episode_index
            self.calls = 0
            self.generator = torch.Generator(device='cpu')

        @torch.no_grad()
        def select(self, state_1d, eval_mode=False):
            feat = torch.as_tensor(
                np.asarray(state_1d, dtype=np.float32).reshape(-1)
            ).unsqueeze(0)
            # full_chunk selects every CHUNK_LEN steps, so the step index
            # at the c-th call is c * CHUNK_LEN.
            self.generator.manual_seed(CANDIDATE_SEED_BASE
                                       + self.episode_index * 10000
                                       + self.calls * CHUNK_LEN)
            noises = torch.randn(NUM_CANDIDATES, CHUNK_LEN * ACTION_DIM,
                                 generator=self.generator)
            feat_n = feat.repeat(NUM_CANDIDATES, 1)
            cands = self.policy.sample_chunk(feat_n, noises)
            score = self.policy._agg(self.policy.critic(feat_n, cands)) \
                .squeeze(-1)
            self.calls += 1
            return cands[int(score.argmax())].cpu().numpy().reshape(
                CHUNK_LEN, ACTION_DIM)

    sigma = 0.2
    new_actions, _ = rollout('full_chunk', sigma)
    old_actions = []
    env = make_environment(sigma)
    policy = make_policy(env.observation_space.shape[0])
    for episode_index, reset_seed in enumerate(RESET_SEEDS):
        selector = SeededCandidateSelector(policy, episode_index)
        eval_chunk_in_env(env, policy, 1, 'state', CHUNK_LEN,
                          selector=selector, execution='full_chunk',
                          reset_seeds=[reset_seed])
    old_actions = [a.copy() for a in env.actions]
    env.env.close()
    assert_same_actions(new_actions, old_actions)

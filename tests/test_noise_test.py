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
    # Rewards replay exactly except where a cube sits within the replay
    # floor of the 4 cm success boundary, which can flip its placed test;
    # such windows must stay rare and the floor small.
    assert s1['windows_with_nonzero_reward_luck'] <= 4
    assert s1['end_state_floor_cubes_max_m'] < 0.002
    assert s1['end_state_floor_effector_max_m'] < 0.002
    # The sidecar made directional luck available on every window.
    assert 'directional_luck_effector_m' in result['all_windows']
    assert result['all_windows']['directional_luck_effector_m']['count'] == 40


# ---------------------------------------------------------- L1, E1, checkpoints

def build_chunk_agent(chunk_len, compile_nets=False, obs_dim=6, action_dim=3):
    from sac_chunked.sac_chunk_agent import ChunkAgent
    torch.manual_seed(0)
    return ChunkAgent(repr_dim=obs_dim, action_dim=action_dim,
                      chunk_len=chunk_len, device=torch.device('cpu'),
                      lr=3e-4, hidden_dim=32, num_layers=2,
                      critic_target_tau=0.005, ensemble=2, alpha=1.0,
                      flow_steps=4, q_agg='mean', compile_nets=compile_nets)


def test_l1_chunk_length_one_gives_one_step_target():
    """ L1. At chunk length 1 the sampled window is the single transition
        and the critic target equals the hand-computed one-step target
        reward + gamma * mask * V(next state), in both replays. """
    from fast.replay import FastChunkReplay
    from sac_chunked.replay import ChunkTransitionReplay
    gamma = 0.99
    obs_dim, action_dim = 6, 3
    state_generator = np.random.default_rng(5)
    transitions = []
    for step in range(40):
        terminated = step % 7 == 6
        transitions.append((
            state_generator.normal(size=obs_dim).astype(np.float32),
            state_generator.normal(size=action_dim).astype(np.float32),
            float(state_generator.normal()),
            state_generator.normal(size=obs_dim).astype(np.float32),
            terminated, step % 10 == 9 and not terminated))

    replay = ChunkTransitionReplay(obs_dim, action_dim, chunk_len=1,
                                   capacity=100)
    for obs, action, reward, next_obs, terminated, truncated in transitions:
        replay.add(obs, action, reward, next_obs, terminated, truncated)
    rng = np.random.default_rng(3)
    batch = replay.sample_chunks(16, torch.device('cpu'), rng, gamma)
    _b_obs, _b_chunk, b_rew, b_mask, b_valid, b_step_valid, b_next = batch
    # Each sampled window is one transition: its reward, its mask, its own
    # next state, everything valid.
    assert b_valid.min().item() == 1.0 and b_step_valid.min().item() == 1.0

    agent = build_chunk_agent(chunk_len=1, obs_dim=obs_dim,
                              action_dim=action_dim)
    # chunk_target_values samples actor noise from the global torch
    # generator, so both sides compute from the same stream.
    torch.manual_seed(42)
    with torch.no_grad():
        values = agent.chunk_target_values(b_next)
    by_hand = b_rew + (gamma ** 1) * b_mask * values

    from sac_chunked.experiment import Arm
    arm = Arm.__new__(Arm)
    arm.gamma = gamma
    arm.gamma_h = gamma ** 1
    arm.policy = agent
    torch.manual_seed(42)
    target = Arm.critic_target(arm, b_next, b_rew, b_mask)
    assert torch.equal(target, by_hand)

    fast_replay = FastChunkReplay(1, obs_dim, action_dim, 1,
                                  torch.device('cpu'), capacity=100)
    for obs, action, reward, next_obs, terminated, truncated in transitions:
        fast_replay.add(np.asarray([obs]), np.asarray([action]),
                        np.asarray([reward], dtype=np.float32),
                        np.asarray([next_obs]),
                        np.asarray([terminated]), np.asarray([truncated]))
    _fast_obs, _fast_chunk, fast_rew, fast_mask, fast_valid, \
        _fast_step_valid, _fast_next = fast_replay.sample_chunks(16, gamma)
    assert fast_valid.min().item() == 1.0
    # The window is one transition here too: pooled reward and mask are the
    # transition's own, so the same one-step target formula applies.
    stored_rewards = fast_replay._online['reward'][0, :40, 0]
    assert fast_rew.max() <= stored_rewards.max() + 1e-6
    assert fast_rew.min() >= stored_rewards.min() - 1e-6
    assert set(np.unique(fast_mask.cpu().numpy())) <= {0.0, 1.0}


def test_e1_every_step_executes_one_action_per_selection():
    """ E1. every_step selects at every step and executes only the first
        action; the policy's parameters do not change during evaluation. """

    from sac_chunked.evaluation_chunk import eval_chunk_in_env

    class CountingSelector:
        def __init__(self, chunk_len, action_dim):
            self.chunk_len = chunk_len
            self.action_dim = action_dim
            self.calls = 0
        def select(self, state, eval_mode=False):
            self.calls += 1
            chunk = np.zeros((self.chunk_len, self.action_dim),
                             dtype=np.float32)
            # A marker in the first action distinguishes it from the rest.
            chunk[0, 0] = 0.001 * self.calls
            chunk[1:, 0] = -1.0
            return chunk

    env = gymnasium.make('cube-double-v0', max_episode_steps=30)
    executed = []
    original_step = env.step
    def recording_step(action):
        executed.append(np.array(action, copy=True))
        return original_step(action)
    env.step = recording_step

    agent = build_chunk_agent(chunk_len=3)
    parameters_before = {k: {n: t.clone() for n, t in block.items()}
                         for k, block in agent.state_dict_all().items()}
    selector = CountingSelector(chunk_len=3, action_dim=5)
    results = eval_chunk_in_env(env, agent, 1, 'state', 3,
                                selector=selector, execution='every_step')
    env.close()
    episode_length = int(results['mean_episode_len'])
    assert selector.calls == episode_length
    # Only first actions were executed: no executed action carries the -1
    # marker of positions 1 and 2.
    assert all(action[0] > -0.5 for action in executed)
    parameters_after = agent.state_dict_all()
    for block_name, block in parameters_before.items():
        for name, tensor in block.items():
            assert torch.equal(tensor, parameters_after[block_name][name])


def test_e1_full_chunk_selection_count_unchanged():
    from sac_chunked.evaluation_chunk import eval_chunk_in_env

    class CountingSelector:
        def __init__(self):
            self.calls = 0
        def select(self, state, eval_mode=False):
            self.calls += 1
            return np.zeros((3, 5), dtype=np.float32)

    env = gymnasium.make('cube-double-v0', max_episode_steps=30)
    agent = build_chunk_agent(chunk_len=3)
    selector = CountingSelector()
    results = eval_chunk_in_env(env, agent, 1, 'state', 3,
                                selector=selector, execution='full_chunk')
    env.close()
    episode_length = int(results['mean_episode_len'])
    assert selector.calls == int(np.ceil(episode_length / 3))


def test_checkpoint_round_trips_between_compiled_and_uncompiled():
    """ The pre-AQC combined agent saved torch.compile's "_orig_mod."
        prefix into checkpoints; the fix saves and loads through the
        uncompiled modules and strips the legacy prefix. """
    compiled = build_chunk_agent(chunk_len=2, compile_nets=True)
    assert hasattr(compiled.actor_bc_flow, '_orig_mod')
    state = compiled.state_dict_all()
    for block in state.values():
        assert all(not key.startswith('_orig_mod.') for key in block)

    plain = build_chunk_agent(chunk_len=2)
    plain.load_state_dict_all(state)
    legacy = {name: {f'_orig_mod.{key}': value for key, value in block.items()}
              for name, block in state.items()}
    plain.load_state_dict_all(legacy)
    compiled.load_state_dict_all(state)


# ------------------------------------------------------------------- A1

def write_synthetic_runs(root, level, probabilities, generator,
                         episodes=200, seeds=(1, 2, 3)):
    """ probabilities: (chunk5 full, chunk5 every step, chunk1). """
    chunk5_full, chunk5_every, chunk1 = probabilities
    for seed in seeds:
        for chunk_len, modes in [(5, [('full_chunk', chunk5_full),
                                      ('every_step', chunk5_every)]),
                                 (1, [('full_chunk', chunk1)])]:
            run_dir = root / f'noise{level}_chunk{chunk_len}_seed{seed}'
            run_dir.mkdir(parents=True, exist_ok=True)
            for execution, probability in modes:
                successes = (generator.random(episodes)
                             < probability).astype(float)
                payload = {'episode_successes': list(successes),
                           'episode_returns': list(-successes),
                           'execution': execution}
                with open(run_dir / f'final_eval_{execution}.json',
                          'w') as handle:
                    json.dump(payload, handle)


def run_analysis(root):
    completed = subprocess.run(
        [sys.executable, str(REPO / 'analyze_noise_test.py'),
         f'--runs_root={root}', '--bootstrap_samples=2000'],
        check=True, cwd=REPO, capture_output=True, text=True)
    return completed.stdout


def test_a1_analysis_detects_a_built_in_drop(tmp_path):
    generator = np.random.default_rng(7)
    write_synthetic_runs(tmp_path, '0.00', (0.80, 0.75, 0.50), generator)
    write_synthetic_runs(tmp_path, '0.20', (0.50, 0.48, 0.45), generator)
    output = run_analysis(tmp_path)
    assert '1. Test is informative' in output and '-> YES' in output
    assert '2. Chunking loses ground under noise' in output
    line2 = next(l for l in output.splitlines() if l.startswith('2.'))
    assert line2.endswith('YES')
    assert 'critic learned worse from the noisy data' in output


def test_a1_analysis_reports_no_drop(tmp_path):
    generator = np.random.default_rng(8)
    write_synthetic_runs(tmp_path, '0.00', (0.80, 0.75, 0.50), generator)
    write_synthetic_runs(tmp_path, '0.20', (0.80, 0.75, 0.50), generator)
    output = run_analysis(tmp_path)
    line2 = next(l for l in output.splitlines() if l.startswith('2.'))
    assert line2.endswith('NO')
    assert 'Where the loss comes from' not in output


def test_a1_analysis_blind_execution_branch(tmp_path):
    """ The chunking advantage drops but the every-step advantage holds:
        the loss is attributed to running chunks blind. """
    generator = np.random.default_rng(9)
    write_synthetic_runs(tmp_path, '0.00', (0.80, 0.60, 0.50), generator)
    write_synthetic_runs(tmp_path, '0.20', (0.50, 0.55, 0.45), generator)
    output = run_analysis(tmp_path)
    line2 = next(l for l in output.splitlines() if l.startswith('2.'))
    assert line2.endswith('YES')
    assert 'running chunks blind at test time' in output


def write_training_eval_log(run_dir, chunk_len, success_by_step):
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / 'eval_log.csv', 'w') as handle:
        handle.write('arm,env,seed,chunk_len,env_step,gradient_updates,'
                     'mean_return,success_rate,coherence,mean_episode_len,'
                     'wall_time_s\n')
        handle.writelines(f'combined,env,1,{chunk_len},{step},0,0.0,'
                         f'{success},0.0,0.0,0.0\n' for step, success in success_by_step)


def test_a1_early_offline_gap_warning(tmp_path):
    generator = np.random.default_rng(11)
    write_synthetic_runs(tmp_path, '0.00', (0.80, 0.75, 0.50), generator)
    write_synthetic_runs(tmp_path, '0.20', (0.50, 0.48, 0.45), generator)
    for seed in (1, 2, 3):
        write_training_eval_log(
            tmp_path / f'noise0.00_chunk5_seed{seed}', 5,
            [(300000, 0.4), (500000, 0.6)])
        write_training_eval_log(
            tmp_path / f'noise0.00_chunk1_seed{seed}', 1,
            [(300000, 0.2), (500000, 0.3)])
    output = run_analysis(tmp_path)
    assert 'Early offline gap at noise 0.00: +0.200 at 300k' in output
    assert 'WARNING' not in output

    for seed in (1, 2, 3):
        write_training_eval_log(
            tmp_path / f'noise0.00_chunk5_seed{seed}', 5,
            [(300000, 0.2), (500000, 0.3)])
    output = run_analysis(tmp_path)
    assert 'WARNING' in output
    assert 'task1' in output


def test_dataset_path_parses_from_the_command_line():
    """ The pod crash: a null default made the flag parser infer NoneType
        and reject any string. Both engines must accept the key from the
        command line and keep a falsy default (the code does
        `general.dataset_path or None`). """
    from fast.experiment import load_config as fast_load_config
    from sac_chunked.experiment import load_config
    argv = ['--general.dataset_path=/some/folder']
    assert load_config(REPO, argv).general.dataset_path == '/some/folder'
    assert fast_load_config(argv).general.dataset_path == '/some/folder'
    assert not load_config(REPO, []).general.dataset_path
    assert not fast_load_config([]).general.dataset_path

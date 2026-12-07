""" Checks L1-L10 from the AQC brief (Part 9.4): tiny networks, CPU,
    stub world models, seconds each.

      python -m pytest tests/test_aqc_wm.py -q
"""

import types

import numpy as np
import torch

from sac_chunked.aqc_agent import AQCAgent, AQCStepController
from sac_chunked.aqc_wm_execution import (
    ReconsideringCommitmentController,
    WorldModelMonitor,
)
from sac_chunked.evaluation_chunk import eval_chunk_in_env
from sac_chunked.replay import ChunkTransitionReplay
from wm.chunk_proposer import ChunkProposer

DEVICE = torch.device('cpu')
OBS_DIM, ACTION_DIM, HORIZON = 6, 2, 5


def build_agent(seed=0, construction_seed=11, scales=(1, 5)):
    torch.manual_seed(construction_seed)
    agent = AQCAgent(
        repr_dim=OBS_DIM, action_dim=ACTION_DIM, horizon=HORIZON,
        scales=list(scales), expectile=0.9, device=DEVICE, lr=3e-4,
        hidden_dim=32, num_layers=2, critic_target_tau=0.005, ensemble=2,
        num_samples=8, flow_steps=2, q_agg='mean', optimizer='adam',
        weight_decay=1e-4, target_argmax='online',
        score_normalization='standardize', score_epsilon=1e-6, seed=seed)
    agent.gamma = 0.99
    return agent


class StubModel:
    """ Deterministic linear world model over a fixed projection: encode
        is obs @ W; _step adds the padded action through W plus a
        configurable error, with configurable head disagreement. error=0,
        disagreement=0 predicts the ScriptedDynamics below exactly (a
        perfect model); huge values make it useless. """

    def __init__(self, error=0.0, disagreement=0.0, latent_dim=4):
        rng = np.random.default_rng(7)
        self.projection = torch.as_tensor(
            rng.normal(size=(OBS_DIM, latent_dim)), dtype=torch.float32)
        self.error = float(error)
        self.disagreement = float(disagreement)
        self.device = DEVICE
        self.net = types.SimpleNamespace(training=False)

    def encode(self, obs):
        return obs @ self.projection

    def _step(self, z, action):
        padded = torch.zeros(action.shape[0], OBS_DIM)
        padded[:, :ACTION_DIM] = action
        nxt = z + padded @ self.projection + self.error
        dis = torch.full((z.shape[0], 1), self.disagreement)
        return nxt, dis


class RaisingModel:
    """ Any use is a test failure: with both triggers off, the control
        path must never touch the model (check L1). """

    device = DEVICE

    def __getattr__(self, name):
        raise AssertionError(f'world model touched ({name}) with both '
                             f'triggers off')


class ScriptedDynamics:
    """ next_obs = obs + pad(action): linear, so StubModel(error=0) is a
        perfect model of it. Episodes end every episode_length steps. """

    def __init__(self, episode_length=50):
        self.episode_length = int(episode_length)
        self.observation = np.zeros(OBS_DIM, dtype=np.float32)
        self.steps = 0

    def reset(self):
        self.observation = np.zeros(OBS_DIM, dtype=np.float32)
        self.steps = 0
        return self.observation.copy()

    def step(self, action):
        self.observation = self.observation.copy()
        self.observation[:ACTION_DIM] += np.asarray(action,
                                                    dtype=np.float32)
        self.steps += 1
        done = (self.steps % self.episode_length) == 0
        return self.observation.copy(), 0.0, done


def fitted_monitor(model, planned=True, surprise=True, horizon=HORIZON,
                   surprise_samples=None, disagreement_samples=None):
    monitor = WorldModelMonitor(
        model, horizon, planned_checkpoints=planned, surprise=surprise,
        calibration_percentile=99, calibration_samples=256,
        numpy_generator=np.random.default_rng(3))
    if surprise_samples is None:
        surprise_samples = np.full(1000, 0.1)
    if disagreement_samples is None:
        disagreement_samples = np.full((1000, horizon), 0.1)
    monitor.fit_thresholds(surprise_samples, disagreement_samples)
    return monitor


def drive(controller, environment, steps):
    """ begin_episode / action / observe for `steps` environment steps.
        Returns the executed actions. """
    controller.begin_episode()
    observation = environment.reset()
    executed = []
    for _ in range(steps):
        action = controller.action(observation)
        executed.append(np.asarray(action).copy())
        observation, reward, done = environment.step(action)
        controller.observe(observation, reward, done)
        if done:
            controller.begin_episode()
            observation = environment.reset()
    return executed


# --------------------------------------------------------------------- L1

def test_l1_triggers_off_is_bit_identical_to_plain_aqc():
    plain_agent = build_agent(seed=5)
    wm_agent = build_agent(seed=5)
    for p, q in zip(plain_agent.actor_bc_flow.parameters(),
                    wm_agent.actor_bc_flow.parameters()):
        assert torch.equal(p, q)

    plain = AQCStepController(plain_agent)
    monitor = WorldModelMonitor(
        RaisingModel(), HORIZON, planned_checkpoints=False, surprise=False,
        calibration_percentile=99, calibration_samples=16,
        numpy_generator=np.random.default_rng(0))
    reconsidering = ReconsideringCommitmentController(
        wm_agent, monitor, proposer=None, tail='proposer',
        tail_generator=torch.Generator().manual_seed(1))

    actions_plain = drive(plain, ScriptedDynamics(), 1000)
    actions_wm = drive(reconsidering, ScriptedDynamics(), 1000)
    for a, b in zip(actions_plain, actions_wm):
        assert np.array_equal(a, b)
    assert torch.equal(plain_agent.generator.get_state(),
                       wm_agent.generator.get_state())


# --------------------------------------------------------------------- L2

def test_l2_perfect_model_never_triggers():
    agent = build_agent(seed=2)
    monitor = fitted_monitor(StubModel(error=0.0, disagreement=0.0))
    controller = ReconsideringCommitmentController(
        agent, monitor, proposer=None, tail='repeat',
        tail_generator=torch.Generator().manual_seed(1))
    drive(controller, ScriptedDynamics(), 400)
    assert controller._reconsiderations == 0
    assert controller._planned_fired == 0
    assert controller._surprise_fired == 0


# --------------------------------------------------------------------- L3

def test_l3_useless_model_reconsiders_every_mid_chunk_step():
    agent = build_agent(seed=3)
    monitor = fitted_monitor(StubModel(error=1000.0, disagreement=1e6))
    seen_candidate_counts = []
    original = agent.select_from_candidates

    def recording(feat, candidates, scorable=None):
        seen_candidate_counts.append(candidates.shape[0])
        return original(feat, candidates, scorable=scorable)

    agent.select_from_candidates = recording

    def always_long(observation):
        _, chunk, _scale_index = agent.decide(observation, agent.generator)
        return HORIZON, chunk, len(agent.scales) - 1

    controller = ReconsideringCommitmentController(
        agent, monitor, proposer=None, tail='repeat',
        tail_generator=torch.Generator().manual_seed(1),
        decide_fn=always_long)
    drive(controller, ScriptedDynamics(), 300)
    # every mid-chunk step reconsidered (the last observe of the drive may
    # have armed one more than acted on)
    assert controller._mid_chunk_steps > 50
    assert abs(controller._reconsiderations
               - controller._mid_chunk_steps) <= 1
    # the continuation was in the candidate set at every reconsideration
    reconsider_calls = [c for c in seen_candidate_counts
                        if c == agent.num_samples + 1]
    assert len(reconsider_calls) == controller._reconsiderations


# --------------------------------------------------------------------- L4

def test_l4_absolute_calibration_does_not_force_a_rate():
    rng = np.random.default_rng(0)
    offline = np.abs(rng.normal(1.0, 0.3, size=100000))
    monitor = fitted_monitor(
        StubModel(), surprise_samples=offline,
        disagreement_samples=np.tile(offline[:, None], (1, HORIZON)))

    online_same = np.abs(rng.normal(1.0, 0.3, size=20000))
    rate_same = np.mean([monitor.surprise_trigger(v) for v in online_same])
    assert abs(rate_same - 0.01) < 0.005

    online_zero = np.zeros(5000)
    rate_zero = np.mean([monitor.surprise_trigger(v) for v in online_zero])
    assert rate_zero == 0.0

    online_double = np.full(5000, 2.0 * monitor.surprise_threshold)
    rate_double = np.mean([monitor.surprise_trigger(v)
                           for v in online_double])
    assert rate_double == 1.0

    # The FORBIDDEN alternative, implemented here in the test only: rank
    # the current value against the last 5,000 online decisions. A nearly
    # perfect model online (tiny errors) must give ~0% -- the rank keeps
    # firing ~1% regardless, because ranks always spread 0 to 1. This
    # proves the test can catch the project's old flaw.
    online_tiny = np.abs(rng.normal(0.0, 1e-9, size=20000))
    history = list(online_tiny[:5000])
    fired = 0
    for value in online_tiny[5000:]:
        if value > np.percentile(history[-5000:], 99):
            fired += 1
        history.append(value)
    rank_rate = fired / len(online_tiny[5000:])
    absolute_rate = np.mean([monitor.surprise_trigger(v)
                             for v in online_tiny[5000:]])
    assert absolute_rate == 0.0
    assert rank_rate > 0.005, \
        'the rank-based trigger should keep firing on a near-perfect model'


# --------------------------------------------------------------------- L5

def test_l5_continuation_first_action_aligns():
    agent = build_agent(seed=4)
    monitor = fitted_monitor(StubModel())
    controller = ReconsideringCommitmentController(
        agent, monitor, proposer=None, tail='repeat',
        tail_generator=torch.Generator().manual_seed(1))
    chunk = np.arange(HORIZON * ACTION_DIM, dtype=np.float32) \
        .reshape(HORIZON, ACTION_DIM)
    controller._chunk = chunk
    controller._commitment = HORIZON
    observation = np.zeros(OBS_DIM, dtype=np.float32)
    for j in range(1, HORIZON):
        flat, _ = controller._build_continuation(observation, j)
        first = flat.cpu().numpy().reshape(HORIZON, ACTION_DIM)[0]
        assert np.array_equal(first, chunk[j])


# --------------------------------------------------------------------- L6

def test_l6_tail_none_scores_only_short_scales_with_fresh_statistics():
    agent = build_agent(seed=6, scales=(1, 2, 5))
    torch.manual_seed(9)
    feat = torch.randn(1, OBS_DIM)
    fresh = torch.rand(agent.num_samples, agent.chunk_dim) * 2 - 1
    continuation = torch.rand(1, agent.chunk_dim) * 2 - 1
    candidates = torch.cat([fresh, continuation])
    j = 4   # only k <= h - j = 1 scorable for the continuation
    scorable = torch.ones(len(agent.scales), candidates.shape[0],
                          dtype=torch.bool)
    for index, k in enumerate(agent.scales):
        scorable[index, -1] = k <= HORIZON - j

    with_mask = agent.score_scales(feat, candidates, scorable=scorable)
    fresh_only = agent.score_scales(feat, fresh)
    for index, k in enumerate(agent.scales):
        if k <= HORIZON - j:
            continue
        assert torch.isinf(with_mask[index, -1]) \
            and with_mask[index, -1] < 0
        # standardization at this scale used exactly the 32 fresh rows
        assert torch.equal(with_mask[index, :-1], fresh_only[index])


# --------------------------------------------------------------------- L7

class SentinelProposer:
    """ Tail actions no real chunk contains; executing one is a failure. """

    SENTINEL = 99.0

    def propose(self, latents, generator):
        return torch.full((latents.shape[0],
                           HORIZON * ACTION_DIM), self.SENTINEL)


def test_l7_the_tail_is_never_executed():
    agent = build_agent(seed=7)
    monitor = fitted_monitor(StubModel(error=1000.0, disagreement=1e6),
                             planned=False, surprise=True)
    controller = ReconsideringCommitmentController(
        agent, monitor, proposer=SentinelProposer(), tail='proposer',
        tail_generator=torch.Generator().manual_seed(1))

    chunk = 0.01 * np.arange(HORIZON * ACTION_DIM, dtype=np.float32) \
        .reshape(HORIZON, ACTION_DIM)
    decisions = []

    def scripted_decide(observation):
        decisions.append(1)
        return HORIZON, chunk, len(agent.scales) - 1

    controller.decide_fn = scripted_decide

    # force the continuation to win at the LONGEST scale: k = h > h - j
    forced = {'count': 0}
    original = agent.select_from_candidates

    def force_continuation(feat, candidates, scorable=None):
        if candidates.shape[0] == agent.num_samples + 1:
            forced['count'] += 1
            return len(agent.scales) - 1, candidates.shape[0] - 1
        return original(feat, candidates, scorable=scorable)

    agent.select_from_candidates = force_continuation

    environment = ScriptedDynamics(episode_length=1000)
    executed = drive(controller, environment, 12)
    assert forced['count'] >= 1
    assert len(decisions) >= 2
    for action in executed:
        assert not np.any(np.isclose(action, SentinelProposer.SENTINEL)), \
            'a tail action reached the environment'
    # after the first reconsideration (at j = 1, surprise fires every
    # step), the continuation won at k = h, so exactly h - j = 4 more
    # real actions ran before the next normal decision: decision 2 came
    # at step h + ... the first 5 executed actions are chunk rows 0..4
    for position in range(HORIZON):
        assert np.allclose(executed[position], chunk[position])


# --------------------------------------------------------------------- L8

def test_l8_thresholds_are_depth_matched():
    monitor = fitted_monitor(StubModel(), planned=True, surprise=False)
    monitor.disagreement_thresholds = [1e9, 1e-9, 1e9, 1e9, 1e9]
    assert monitor.planned_checkpoint([1.0, 1.0, 1.0, 1.0]) == 2
    monitor.disagreement_thresholds = [1e-9, 1e9, 1e9, 1e9, 1e9]
    assert monitor.planned_checkpoint([1.0, 1.0, 1.0, 1.0]) == 1
    monitor.disagreement_thresholds = [1e9] * 5
    assert monitor.planned_checkpoint([1.0, 1.0, 1.0, 1.0]) is None

    # through the controller: the checkpoint lands where the depth's own
    # threshold is exceeded, not where any other depth's would be
    agent = build_agent(seed=8)
    controller = ReconsideringCommitmentController(
        agent, monitor, proposer=None, tail='repeat',
        tail_generator=torch.Generator().manual_seed(1))
    monitor.disagreement_thresholds = [1e9, 1e-9, 1e9, 1e9, 1e9]
    chunk = np.zeros((HORIZON, ACTION_DIM), dtype=np.float32)
    # StubModel's disagreement is 0.0 -- raise it so depth 2 exceeds 1e-9
    monitor.model = StubModel(disagreement=1.0)
    controller._start_monitored(np.zeros(OBS_DIM, dtype=np.float32),
                                chunk, HORIZON, position=0)
    assert controller._checkpoint == 2


# --------------------------------------------------------------------- L9

class FakeGymEnvironment:
    """ The gymnasium surface eval_chunk_in_env touches. """

    def __init__(self):
        self.dynamics = ScriptedDynamics(episode_length=20)
        self.seeds = []

    def reset(self, seed=None):
        self.seeds.append(seed)
        return self.dynamics.reset(), {}

    def step(self, action):
        observation, reward, done = self.dynamics.step(action)
        return observation, reward, done, False, {'success': False}


def test_l9_evaluation_is_read_only():
    agent = build_agent(seed=9)
    monitor = fitted_monitor(StubModel())
    replay = ChunkTransitionReplay(OBS_DIM, ACTION_DIM, HORIZON,
                                   capacity=100)
    replay.add(np.zeros(OBS_DIM), np.zeros(ACTION_DIM), 0.0,
               np.zeros(OBS_DIM), False)

    training_generator_state = agent.generator.get_state().clone()
    numpy_state = agent.numpy_generator.bit_generator.state
    thresholds_before = (monitor.surprise_threshold,
                         list(monitor.disagreement_thresholds))
    replay_before = (replay.idx, replay.size,
                     replay.obs.copy(), replay.action.copy())

    agent.begin_evaluation(step=12345, seed=9)
    evaluation_controller = ReconsideringCommitmentController(
        agent, monitor, proposer=None, tail='repeat',
        tail_generator=torch.Generator().manual_seed(99),
        generator=agent.evaluation_generator)
    results = eval_chunk_in_env(
        FakeGymEnvironment(), agent, 3, 'state', HORIZON,
        controller=evaluation_controller, episode_seed_base=777)
    assert np.isfinite(results['mean_return'])

    assert torch.equal(agent.generator.get_state(),
                       training_generator_state)
    assert agent.numpy_generator.bit_generator.state == numpy_state
    assert monitor.surprise_threshold == thresholds_before[0]
    assert list(monitor.disagreement_thresholds) == thresholds_before[1]
    assert (replay.idx, replay.size) == replay_before[:2]
    assert np.array_equal(replay.obs, replay_before[2])
    assert np.array_equal(replay.action, replay_before[3])


# -------------------------------------------------------------------- L10

def test_l10_proposer_copies_aqc_behaviour_policy():
    from arms.aqc_wm_arm import ProposerPolicyFacade
    agent = build_agent(seed=10)
    model = StubModel(latent_dim=4)
    world_model_generator = torch.Generator().manual_seed(555)
    facade = ProposerPolicyFacade(agent, world_model_generator)
    proposer = ChunkProposer(4, HORIZON * ACTION_DIM, DEVICE, hidden=16,
                             lr=1e-3)

    states = torch.randn(32, OBS_DIM)
    # the facade's target IS AQC's behaviour policy for the same noise
    probe = torch.Generator().manual_seed(555)
    expected_noise = agent.noise(32, probe)
    expected_target = agent.compute_flow_actions(states, expected_noise)

    captured = {}
    original = agent.compute_flow_actions

    def capture(feat, noises):
        captured['noise'] = noises.clone()
        captured['target'] = original(feat, noises)
        return captured['target']

    agent.compute_flow_actions = capture
    before = agent.generator.get_state().clone()
    proposer.train_step(facade, model, states)
    agent.compute_flow_actions = original

    assert torch.equal(captured['noise'], expected_noise)
    assert torch.equal(captured['target'], expected_target)
    # the proposer's training consumed the WORLD MODEL's generator, never
    # AQC's training stream
    assert torch.equal(agent.generator.get_state(), before)

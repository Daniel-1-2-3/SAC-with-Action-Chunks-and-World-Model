""" Checks T1-T7 from the AQC brief (Part 9.3): tiny networks, CPU,
    seconds each.

      python -m pytest tests/test_aqc.py -q
"""

import numpy as np
import pytest
import torch

from sac_chunked.aqc_agent import (
    AQCAgent,
    AQCStepController,
    expectile_weight,
    prefix_pool,
)
from sac_chunked.chunk_utils import pool_chunk_np, step_valid_np
from sac_chunked.qc_agent import QCAgent
from sac_chunked.replay import ChunkTransitionReplay

DEVICE = torch.device('cpu')
GAMMA = 0.99


def build_aqc(repr_dim=8, action_dim=2, horizon=4, scales=(1, 4),
              optimizer='adam', seed=0, num_samples=8, flow_steps=3,
              score_normalization='standardize', compile_nets=False):
    agent = AQCAgent(
        repr_dim=repr_dim, action_dim=action_dim, horizon=horizon,
        scales=list(scales), expectile=0.9, device=DEVICE, lr=3e-4,
        hidden_dim=32, num_layers=2, critic_target_tau=0.005, ensemble=2,
        num_samples=num_samples, flow_steps=flow_steps, q_agg='mean',
        optimizer=optimizer, weight_decay=1e-4, target_argmax='online',
        score_normalization=score_normalization, score_epsilon=1e-6,
        seed=seed, compile_nets=compile_nets)
    agent.gamma = GAMMA
    return agent


def random_window_batch(batch=16, horizon=4, repr_dim=8, action_dim=2,
                        seed=3, boundary_fraction=0.4):
    """ Random h-step windows, a fraction crossing episode boundaries and
        terminations, as torch tensors plus the raw numpy pieces. """
    rng = np.random.default_rng(seed)
    rewards = rng.normal(size=(batch, horizon)).astype(np.float32)
    terminals = (rng.random((batch, horizon))
                 < boundary_fraction / horizon).astype(np.float32)
    masks = np.where(
        (terminals > 0) & (rng.random((batch, horizon)) < 0.5),
        0.0, 1.0).astype(np.float32)
    obs = rng.normal(size=(batch, repr_dim)).astype(np.float32)
    actions = rng.uniform(-1, 1, size=(batch, horizon, action_dim)) \
        .astype(np.float32)
    next_obs = rng.normal(size=(batch, horizon, repr_dim)).astype(np.float32)
    step_valid = step_valid_np(terminals)
    to = lambda x: torch.as_tensor(x, device=DEVICE)
    torch_batch = {
        'obs': to(obs), 'actions': to(actions), 'rewards': to(rewards),
        'masks': to(masks), 'step_valid': to(step_valid),
        'next_obs': to(next_obs),
    }
    numpy_parts = {'rewards': rewards, 'masks': masks,
                   'terminals': terminals, 'step_valid': step_valid}
    return torch_batch, numpy_parts


# --------------------------------------------------------------------- T1

def test_t1_update_and_act_match_restored_qc_port():
    """ With identical batches, identical noise and copied weights, one
        update of AQC's long critic and behaviour policy equals the
        restored QCAgent's update to 1e-5 relative, and AQC with K = {h}
        picks the same chunk as QCAgent's act rule. Both sides run adam
        (Daniel's A7 ruling: the AdamW default is AQC-specific). """
    h, A, R, B, N = 4, 2, 8, 16, 8
    torch.manual_seed(11)
    qc = QCAgent(repr_dim=R, action_dim=A, chunk_len=h, device=DEVICE,
                 lr=3e-4, hidden_dim=32, num_layers=2,
                 critic_target_tau=0.005, ensemble=2, num_samples=N,
                 flow_steps=3)
    aqc = build_aqc(repr_dim=R, action_dim=A, horizon=h, scales=(h,),
                    optimizer='adam', num_samples=N)
    aqc.actor_bc_flow.load_state_dict(qc.actor_bc_flow.state_dict())
    aqc.long_critic.load_state_dict(qc.critic.state_dict())
    aqc.long_critic_target.load_state_dict(qc.critic_target.state_dict())

    # --- act rule first, on the exact same candidates (weights are copies)
    feat = torch.randn(1, R)
    torch.manual_seed(21)
    qc_chunk = qc.best_of_n(feat)                       # draws (1*N, D)
    torch.manual_seed(21)
    noises = torch.randn(N, h * A)
    candidates = aqc.sample_candidate_chunks(feat, N, aqc.generator,
                                             noises=noises)
    _, pick = aqc.select_from_candidates(feat, candidates)
    assert torch.equal(candidates[pick], qc_chunk[0])

    # --- one update with injected identical noise
    batch, parts = random_window_batch(batch=B, horizon=h, repr_dim=R,
                                       action_dim=A)
    pooled, mask_h, valid_h = pool_chunk_np(
        parts['rewards'], parts['masks'], parts['terminals'], GAMMA)
    chunk_flat = batch['actions'].reshape(B, h * A)
    next_h = batch['next_obs'][:, h - 1]

    torch.manual_seed(31)
    target_noises = torch.randn(B * N, h * A)
    bc_z0 = torch.randn(B, h * A)
    bc_t = torch.rand(B, 1)

    torch.manual_seed(31)
    with torch.no_grad():
        qc_target = torch.as_tensor(pooled) \
            + GAMMA ** h * torch.as_tensor(mask_h) \
            * qc.chunk_target_values(next_h)
    qc.update(batch['obs'], chunk_flat, qc_target,
              torch.as_tensor(valid_h), bc_feat=batch['obs'],
              bc_chunk=chunk_flat, bc_valid=batch['step_valid'])
    qc.update_target()   # the loop calls this right after update

    aqc.update(batch, injected={'target_noises': target_noises,
                                'bc_z0': bc_z0, 'bc_t': bc_t})

    for p, q in zip(aqc.long_critic.parameters(), qc.critic.parameters()):
        assert torch.allclose(p, q, rtol=1e-5, atol=1e-6)
    for p, q in zip(aqc.actor_bc_flow.parameters(),
                    qc.actor_bc_flow.parameters()):
        assert torch.allclose(p, q, rtol=1e-5, atol=1e-6)
    for p, q in zip(aqc.long_critic_target.parameters(),
                    qc.critic_target.parameters()):
        assert torch.allclose(p, q, rtol=1e-5, atol=1e-6)


def test_full_update_with_partial_scales_runs_and_is_finite():
    """ Regression guard: one update with partial scales present (the
        multi-scale path T1 does not exercise) returns finite losses for
        every network and leaves parameters finite. """
    agent = build_aqc(horizon=4, scales=(1, 2, 4))
    batch, _ = random_window_batch(horizon=4)
    metrics = agent.update(batch)
    expected = {'long_critic_loss', 'long_value_loss',
                'behaviour_policy_loss', 'partial_critic_loss_k1',
                'partial_value_loss_k1', 'partial_critic_loss_k2',
                'partial_value_loss_k2'}
    assert expected <= set(metrics)
    assert all(np.isfinite(v) for v in metrics.values())
    for p in agent.partial_critics.parameters():
        assert torch.isfinite(p).all()


# --------------------------------------------------------------------- T2

def slow_prefix_reference(rewards, masks, terminals, gamma, k):
    """ Plain-Python per-window prefix quantities. """
    batch, _horizon = rewards.shape
    pooled = np.zeros(batch)
    mask = np.zeros(batch)
    valid = np.zeros(batch)
    for b in range(batch):
        total, discount = 0.0, 1.0
        for j in range(k):
            total += discount * float(rewards[b, j])
            discount *= gamma
        pooled[b] = total
        mask[b] = min(float(masks[b, j]) for j in range(k))
        ended = any(float(terminals[b, j]) > 0 for j in range(k - 1))
        valid[b] = 0.0 if ended else 1.0
    return pooled, mask, valid


def test_t2_prefix_pooling_matches_slow_loop_and_sample_chunks():
    h = 5
    batch, parts = random_window_batch(batch=64, horizon=h,
                                       boundary_fraction=1.5, seed=9)
    for k in (1, 2, 3, 5):
        pooled, mask_k, valid_k = prefix_pool(
            batch['rewards'], batch['masks'], batch['step_valid'],
            GAMMA, k)
        ref_pool, ref_mask, ref_valid = slow_prefix_reference(
            parts['rewards'], parts['masks'], parts['terminals'], GAMMA, k)
        assert np.allclose(pooled.numpy().ravel(), ref_pool, atol=1e-5)
        assert np.array_equal(mask_k.numpy().ravel(), ref_mask)
        assert np.array_equal(valid_k.numpy().ravel(), ref_valid)
        # the next observation at prefix k is next_obs[:, k - 1]
        assert batch['next_obs'][:, k - 1].shape == batch['obs'].shape

    # at k = h, equal to sample_chunks' output for the same start indices
    obs_dim, action_dim = 4, 2
    replay = ChunkTransitionReplay(obs_dim, action_dim, h, capacity=2000)
    rng = np.random.default_rng(1)
    for t in range(600):
        done = (t % 37) == 36
        replay.add(rng.normal(size=obs_dim), rng.uniform(-1, 1, action_dim),
                   float(rng.normal()), rng.normal(size=obs_dim),
                   terminated=done and (t % 2 == 0),
                   truncated=done and (t % 2 == 1))
    out_chunks = replay.sample_chunks(32, DEVICE,
                                      np.random.default_rng(7), GAMMA)
    windows = replay.sample_model_windows(32, h, DEVICE,
                                          np.random.default_rng(7))
    c_obs, c_chunk, c_rew, c_mask, c_valid, c_step_valid, c_next = out_chunks
    pooled, mask_h, valid_h = prefix_pool(
        windows['reward'][..., 0], windows['mask'][..., 0],
        windows['valid'][..., 0], GAMMA, h)
    assert torch.equal(windows['obs'][:, 0], c_obs)
    assert torch.equal(
        windows['action'].reshape(32, h * action_dim), c_chunk)
    assert torch.allclose(pooled, c_rew, atol=1e-5)
    assert torch.equal(mask_h, c_mask)
    assert torch.equal(valid_h, c_valid)
    assert torch.equal(windows['valid'][..., 0], c_step_valid)
    assert torch.equal(windows['next_obs'][:, h - 1], c_next)


# --------------------------------------------------------------------- T3

class ConstantValue(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = float(value)

    def forward(self, feat):
        return torch.full((feat.shape[0], 1), self.value)


def test_t3_partial_bootstrap_uses_discount_k_and_mask_at_k():
    agent = build_aqc(horizon=4, scales=(2, 4))
    agent.long_value_target = ConstantValue(10.0)
    rewards = torch.tensor([[1.0, 2.0, 4.0, 8.0]])
    masks = torch.tensor([[1.0, 1.0, 0.0, 1.0]])
    terminals = np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    step_valid = torch.as_tensor(step_valid_np(terminals))
    next_obs = torch.zeros(1, 4, 8)

    target, valid = agent.partial_critic_bootstrap(
        2, rewards, masks, step_valid, next_obs)
    # discount^2, both masks 1 at k=2, no termination before position 1
    expected = 1.0 + GAMMA * 2.0 + GAMMA ** 2 * 1.0 * 10.0
    assert target.item() == pytest.approx(expected, rel=1e-6)
    assert valid.item() == 1.0

    # at k = 3 the mask at k is 0 (position 2's mask), so no bootstrap,
    # and the power would be discount^3 if it applied
    agent3 = build_aqc(horizon=4, scales=(3, 4))
    agent3.long_value_target = ConstantValue(10.0)
    target3, valid3 = agent3.partial_critic_bootstrap(
        3, rewards, masks, step_valid, next_obs)
    assert target3.item() == pytest.approx(
        1.0 + GAMMA * 2.0 + GAMMA ** 2 * 4.0, rel=1e-6)
    # the window terminated at position 2, so validity at k=4 is 0 while
    # validity at k=3 is 1 (no terminal before position 2)
    assert valid3.item() == 1.0
    _, valid4 = prefix_pool(rewards, masks, step_valid, GAMMA, 4)[1:]
    assert valid4.item() == 0.0


# --------------------------------------------------------------------- T4

def test_t4_expectile_fits_above_the_mean_to_the_closed_form():
    rng = np.random.default_rng(0)
    values = rng.normal(loc=2.0, scale=3.0, size=1000)
    expectile = 0.9

    def imbalance(v):
        up = np.maximum(values - v, 0).sum()
        down = np.maximum(v - values, 0).sum()
        return expectile * up - (1 - expectile) * down

    lo, hi = values.min(), values.max()
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if imbalance(mid) > 0:
            lo = mid
        else:
            hi = mid
    closed_form = 0.5 * (lo + hi)

    data = torch.as_tensor(values, dtype=torch.float32)
    v = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.Adam([v], lr=0.05)
    for _ in range(3000):
        residual = data - v
        loss = (expectile_weight(residual, expectile) * residual ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    fitted = float(v.detach())
    assert fitted > values.mean()
    assert abs(fitted - closed_form) / abs(closed_form) < 0.01


# --------------------------------------------------------------------- T5

def brute_force_select(agent, feat, candidates):
    """ The formula as written, plain loops, explicit tie-breaking. """
    best = None
    scores = {}
    for scale_index, k in enumerate(agent.scales):
        per_scale = []
        for i in range(candidates.shape[0]):
            prefix = candidates[i:i + 1, :agent.action_dim * k]
            q = agent._critic_at_scale(k)(feat, prefix).mean(0).item()
            v = agent._value_at_scale(k)(feat).item()
            per_scale.append((q - v) / (GAMMA ** k))
        if agent.score_normalization == 'standardize':
            mean = float(np.mean(per_scale))
            std = float(np.std(per_scale))
            per_scale = [(s - mean) / (std + agent.score_epsilon)
                         for s in per_scale]
        for i, s in enumerate(per_scale):
            scores[(scale_index, i)] = s
    for scale_index in range(len(agent.scales)):
        for i in range(candidates.shape[0]):
            s = scores[(scale_index, i)]
            if best is None or s > best[0] + 1e-12:
                best = (s, scale_index, i)
    return best[1], best[2]


def test_t5_selection_matches_brute_force_and_tie_breaking():
    agent = build_aqc(horizon=4, scales=(1, 2, 4))
    torch.manual_seed(5)
    feat = torch.randn(1, 8)
    for trial in range(5):
        torch.manual_seed(100 + trial)
        candidates = torch.rand(12, agent.chunk_dim) * 2 - 1
        got = agent.select_from_candidates(feat, candidates)
        want = brute_force_select(agent, feat, candidates)
        assert got == want

    # deliberate EXACT ties: constant critics returning discount^k with
    # zero value baselines and no standardization give every (scale,
    # candidate) the score discount^k / discount^k = exactly 1.0 in
    # float, so the winner must be the first scale in K's order and
    # candidate index 0. (Identical candidates do NOT produce exact ties
    # under standardization: the mean of n equal floats can round one
    # ulp away, and the z-score divides that ulp by epsilon.)
    class ConstantCritic(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.value = float(value)

        def forward(self, feat, chunk):
            return torch.full((2, feat.shape[0], 1), self.value)

    tied_agent = build_aqc(horizon=4, scales=(1, 2, 4),
                           score_normalization='none')
    tied_agent.long_value = ConstantValue(0.0)
    tied_agent.long_critic = ConstantCritic(GAMMA ** 4)
    for k in (1, 2):
        tied_agent.partial_values[str(k)] = ConstantValue(0.0)
        tied_agent.partial_critics[str(k)] = ConstantCritic(GAMMA ** k)
    tied = torch.rand(6, tied_agent.chunk_dim) * 2 - 1
    scale_index, candidate_index = tied_agent.select_from_candidates(
        feat, tied)
    assert (scale_index, candidate_index) == (0, 0)


# --------------------------------------------------------------------- T6

def test_t6_value_functions_cancel_only_under_standardization():
    torch.manual_seed(2)
    feat = torch.randn(1, 8)
    agent = build_aqc(horizon=4, scales=(1, 4),
                      score_normalization='standardize')
    torch.manual_seed(3)
    candidates = torch.rand(10, agent.chunk_dim) * 2 - 1
    baseline = agent.select_from_candidates(feat, candidates)
    # moderate constants: the cancellation is exact in real arithmetic;
    # a shift of 1e6 would quantize float32 score differences away, which
    # is a float artifact, not a property of the selection rule
    for constant in (0.0, -5.0, 42.0):
        agent.long_value = ConstantValue(constant)
        agent.partial_values['1'] = ConstantValue(-constant - 7.0)
        assert agent.select_from_candidates(feat, candidates) == baseline

    plain = build_aqc(horizon=4, scales=(1, 4), score_normalization='none')
    plain.long_critic.load_state_dict(agent.long_critic.state_dict())
    plain.partial_critics.load_state_dict(agent.partial_critics.state_dict())
    picks = set()
    for constant in (0.0, 1e6, -1e6):
        plain.long_value = ConstantValue(constant)
        plain.partial_values['1'] = ConstantValue(0.0)
        picks.add(plain.select_from_candidates(feat, candidates))
    assert len(picks) > 1, \
        'without standardization the value constants must be able to move the pick'


# --------------------------------------------------------------------- T7

def test_t7_controller_executes_exact_commitments():
    agent = build_aqc(horizon=5, scales=(1, 5))
    chunk_a = np.arange(10, dtype=np.float32).reshape(5, 2)
    chunk_b = -np.arange(10, dtype=np.float32).reshape(5, 2)
    script = [(1, chunk_a, 0), (5, chunk_b, 1), (5, chunk_a, 1),
              (1, chunk_b, 0)]
    calls = []

    def decide(observation):
        calls.append(len(calls))
        return script[len(calls) - 1]

    controller = AQCStepController(agent, decide_fn=decide)
    controller.begin_episode()
    observation = np.zeros(8, dtype=np.float32)

    executed = []
    # k* = 1: exactly one action of chunk_a, then a new decision
    executed.append(controller.action(observation))
    controller.observe(observation, 0.0, done=False)
    # k* = 5: five actions of chunk_b
    for step in range(5):
        executed.append(controller.action(observation))
        controller.observe(observation, 0.0, done=False)
    assert len(calls) == 2
    assert np.array_equal(executed[0], chunk_a[0])
    for step in range(5):
        assert np.array_equal(executed[1 + step], chunk_b[step])

    # third decision starts, episode ends after two of its five steps:
    # the next episode begins with a FRESH decision
    executed.append(controller.action(observation))
    controller.observe(observation, 0.0, done=False)
    executed.append(controller.action(observation))
    controller.observe(observation, 0.0, done=True)
    assert len(calls) == 3
    controller.begin_episode()
    first_of_next_episode = controller.action(observation)
    assert len(calls) == 4
    assert np.array_equal(first_of_next_episode, chunk_b[0])

    stats = controller.pop_stats()
    assert stats['select/scale_share_k1'] == pytest.approx(0.5)
    assert stats['select/scale_share_k5'] == pytest.approx(0.5)


def _assert_same_parameters(agent_a, agent_b):
    state_a = agent_a.state_dict_all()
    state_b = agent_b.state_dict_all()
    for name in ('actor_bc_flow', 'long_critic', 'long_critic_target',
                 'long_value', 'long_value_target', 'partial_critics',
                 'partial_critic_targets', 'partial_values'):
        keys_a, keys_b = set(state_a[name]), set(state_b[name])
        assert keys_a == keys_b, name
        for key in keys_a:
            assert torch.equal(state_a[name][key], state_b[name][key]), \
                (name, key)


def test_checkpoint_round_trips_between_compiled_and_uncompiled():
    """ torch.compile wraps modules and used to leak "_orig_mod." into the
        saved keys, so the quick test's uncompiled agents could not load a
        compiled run's checkpoint. Checkpoints must carry clean keys and
        load in both directions. """
    compiled = build_aqc(seed=0, compile_nets=True)
    assert hasattr(compiled.actor_bc_flow, '_orig_mod'), \
        'torch.compile did not wrap the flow net; the test needs it'
    state = compiled.state_dict_all()
    for name in ('actor_bc_flow', 'long_critic', 'long_critic_target'):
        assert all(not key.startswith('_orig_mod.') for key in state[name])

    # compiled -> uncompiled
    uncompiled = build_aqc(seed=1)
    uncompiled.load_state_dict_all(state)
    _assert_same_parameters(compiled, uncompiled)

    # uncompiled -> compiled
    fresh_uncompiled = build_aqc(seed=2)
    compiled_loader = build_aqc(seed=3, compile_nets=True)
    compiled_loader.load_state_dict_all(fresh_uncompiled.state_dict_all())
    _assert_same_parameters(fresh_uncompiled, compiled_loader)


def test_checkpoint_with_legacy_compile_prefix_still_loads():
    """ Checkpoints saved before the fix carry "_orig_mod." on the three
        compiled nets' keys; loading must strip it. """
    source = build_aqc(seed=4)
    state = source.state_dict_all()
    for name in ('actor_bc_flow', 'long_critic', 'long_critic_target'):
        state[name] = {'_orig_mod.' + key: value
                       for key, value in state[name].items()}
    for compile_nets in (False, True):
        loader = build_aqc(seed=5 + int(compile_nets),
                           compile_nets=compile_nets)
        loader.load_state_dict_all(state)
        _assert_same_parameters(source, loader)

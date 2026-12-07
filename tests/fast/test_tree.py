""" Checks T1 and T2: the batched tree equals the old TreeSelector for each
    seed on the same inputs (every test in tests/test_tree_explore.py ported
    to old-against-new form), and the old acceptance properties hold in the
    new engine. CPU, tiny networks. """

import pathlib
import sys
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent))

import elements
import numpy as np
import pytest
import torch

from tdmpc.agent import TDMPC2Model
from wm.chunk_proposer import ChunkProposer
from wm.episode_bandit import EpisodeBandit
from wm.tree_selector import TreeSelector, TreeSwitchSelector
from wm.visit_memory import VisitMemory
from fast.agent import FastChunkAgent
from fast.arms import FastSelector
from fast.tree import (FastWorldModel, FastProposer, FastVisitMemory,
                       FastTreeSelector, FastTreeSwitchSelector)

DEVICE = torch.device('cpu')
OBS, ACT, CL = 8, 2, 3
CHUNK_DIM = ACT * CL


def tiny_tdmpc_cfg(num_dyn=4, dropout=0.0):
    return elements.Config(dict(
        horizon=4, latent_dim=16, mlp_dim=16, enc_dim=16, enc_layers=2,
        simnorm_dim=8, num_q=2, dropout=dropout, num_bins=11, vmin=-10.0,
        vmax=10.0, num_dyn=num_dyn, lr=3e-4, enc_lr_scale=0.3, tau=0.01,
        rho=0.5, consistency_coef=20.0, reward_coef=0.1, value_coef=0.1,
        entropy_coef=1e-4, grad_clip_norm=20.0, q_mode='step',
        chunk_boot_agg='mean', compile_nets=False))


def tree_cfg(**over):
    base = dict(beta=1.0, num_dyn=4, depth=3, beam=2, branch=2, root_bc=4,
                trust_cap=2.0, reach_cap=2.0, min_amount=0.05, ref_every=100,
                ref_rate=0.1, memory_offline=64, memory_online=64,
                memory_refresh_every=100000, memory_k=2, proposer_hidden=16,
                proposer_lr=3e-4, bandit=True, bandit_window=40, bandit_c=1.0)
    base.update(over)
    return elements.Config(base)


def switch_cfg(**over):
    base = dict(signal='both', lookback_chunks=2, rank_window=100,
                min_history=1, constant_stuck=0.5)
    base.update(over)
    return elements.Config(base)


def tiny_agent(seeds):
    return FastChunkAgent(seeds, repr_dim=OBS, action_dim=ACT, chunk_len=CL,
                          device=DEVICE, lr=3e-4, hidden_dim=16, num_layers=2,
                          critic_target_tau=0.005, ensemble=2, alpha=300.0,
                          flow_steps=4, q_agg='mean')


def tiny_model(seeds, num_dyn=4):
    return FastWorldModel(seeds, OBS, ACT, DEVICE, tiny_tdmpc_cfg(num_dyn),
                          0.99, num_dyn=num_dyn, chunk_len=CL)


def fake_replay(n=64, obs_dim=OBS):
    rng = np.random.default_rng(0)
    rep = types.SimpleNamespace()
    obs = rng.normal(size=(n, obs_dim)).astype(np.float32)
    rep.obs = obs
    rep._offline = {'obs': torch.as_tensor(obs)}
    rep.offline_size = n
    return rep


def fast_memory(model, seeds, k=2):
    memory = FastVisitMemory(len(seeds), OBS, DEVICE, offline_size=64,
                             online_size=64, k=k)
    memory.fill_offline(fake_replay(), seeds)
    generators = [torch.Generator(device=DEVICE) for _ in seeds]
    for g, s in zip(generators, seeds):
        g.manual_seed(int(s) + 1)
    memory.refresh(lambda obs, idx: model.encode(obs, seed_indices=idx),
                   list(range(len(seeds))), generators)
    return memory


def fast_tree_selector(agent, model, tree=None, switch=None, bandits=None):
    tree = tree if tree is not None else tree_cfg()
    proposer = FastProposer(agent.seeds, model.latent_dim, CHUNK_DIM, DEVICE,
                            hidden=tree.proposer_hidden, lr=tree.proposer_lr)
    memory = fast_memory(model, agent.seeds)
    if switch is None:
        return FastTreeSelector(agent, model, proposer, memory, 4, 0.99,
                                tree, bandits=bandits)
    return FastTreeSwitchSelector(agent, model, proposer, memory, 4, 0.99,
                                  tree, bandits=bandits, switch=switch)


# --------------------------------------------------------------------- A2

def test_a2_plain_path_equals_combined():
    """ beta=0: the tree selector's decision equals the plain FastSelector's
        for every seed, and consumes exactly the same per-seed agent
        randomness (same generator states afterwards). """
    seeds = [0, 1]
    states = np.stack([np.linspace(-1, 1, OBS), np.linspace(1, -1, OBS)]
                      ).astype(np.float32)

    agent_plain = tiny_agent(seeds)
    plain = FastSelector(agent_plain, 4)
    for s in range(2):
        plain.begin_episode(s)
    chunk_plain = plain.select(states, [0, 1])
    states_plain = [g.get_state().clone() for g in agent_plain.generators]

    agent_tree = tiny_agent(seeds)              # identical init (same seeds)
    model = tiny_model(seeds)
    tree = fast_tree_selector(agent_tree, model, tree=tree_cfg(beta=0.0))
    for s in range(2):
        tree.begin_episode(s)
    chunk_tree = tree.select(states, [0, 1])
    states_tree = [g.get_state().clone() for g in agent_tree.generators]

    assert np.array_equal(chunk_plain, chunk_tree)
    for a, b in zip(states_plain, states_tree):
        assert torch.equal(a, b)

    eval_plain = plain.select(states, [0, 1], eval_mode=True)
    eval_tree = tree.select(states, [0, 1], eval_mode=True)
    assert np.array_equal(eval_plain, eval_tree)


# --------------------------------------------------------------------- A4

def test_a4_imagine_chunk_equals_old_step_loop():
    old = TDMPC2Model(OBS, ACT, DEVICE, tiny_tdmpc_cfg(), 0.99, chunk_len=CL)
    new = tiny_model([0])
    new.load_state_dict_all(0, old.state_dict_all())
    torch.manual_seed(0)
    z = old.net.encode(torch.randn(6, OBS))
    actions = torch.rand(6, CL, ACT) * 2 - 1
    z_old, dis_old = old.imagine_chunk(z, actions)
    z_new, dis_new = new.imagine_chunk(z.unsqueeze(0), actions.unsqueeze(0))
    assert torch.allclose(z_old, z_new[0], atol=1e-6)
    assert torch.allclose(dis_old, dis_new[0], atol=1e-6)
    # terminal value and reward head too (both deterministic)
    assert torch.allclose(old.terminal_value(z),
                          new.terminal_value(z.unsqueeze(0))[0], atol=1e-5)
    assert torch.allclose(old.net.reward_pred(z, actions[:, 0]),
                          new.reward_pred(z.unsqueeze(0),
                                          actions[:, 0].unsqueeze(0))[0],
                          atol=1e-6)


# --------------------------------------------------------------------- A5

def test_a5_unvisitedness_old_vs_new():
    data = np.eye(4, dtype=np.float32).repeat(8, axis=0)

    old = VisitMemory(4, DEVICE, offline_size=32, online_size=8, k=1)
    rep = types.SimpleNamespace(obs=data, offline_size=32)
    old.fill_offline(rep, np.random.default_rng(0))
    old.refresh(lambda x: x)

    new = FastVisitMemory(2, 4, DEVICE, offline_size=32, online_size=8, k=1)
    rep_fast = types.SimpleNamespace(
        _offline={'obs': torch.as_tensor(data)}, offline_size=32)
    # Per-seed fills use per-seed NumPy generators; replicate seed 0's draw
    # to compare against the old memory, which used default_rng(0).
    new.fill_offline(rep_fast, [0, 1])
    generators = [torch.Generator(device=DEVICE) for _ in range(2)]
    for g in generators:
        g.manual_seed(1)
    new.refresh(lambda obs, idx: obs.clone(), [0, 1], generators)

    assert np.isfinite(new.typical_distance).all()
    stored = torch.as_tensor(new.offline_obs[0][:1])
    far = torch.full((1, 4), 50.0)
    queries = torch.stack([torch.cat([stored, far]),
                           torch.cat([stored, far])])
    values = new.unvisitedness(queries, [0, 1])
    assert float(values[0, 0]) == pytest.approx(0.0, abs=1e-5)
    assert float(values[0, 1]) > 10.0
    # old-vs-new on identical contents: rebuild the old store with seed 0's
    # fast sample so the two hold the same rows
    old2 = VisitMemory(4, DEVICE, offline_size=32, online_size=8, k=1)
    old2.offline_obs = new.offline_obs[0].copy()
    old2.refresh(lambda x: x)
    probe = torch.as_tensor(np.random.default_rng(3).normal(
        size=(5, 4)).astype(np.float32))
    old_vals = old2.unvisitedness(probe)
    new_vals = new.unvisitedness(torch.stack([probe, probe]), [0, 1])[0]
    assert torch.allclose(old_vals, new_vals, atol=1e-6)


# --------------------------------------------------------------------- A6

def test_a6_trust_cut():
    seeds = [0, 1]
    agent = tiny_agent(seeds)
    model = tiny_model(seeds)
    selector = fast_tree_selector(agent, model, tree=tree_cfg())
    for s in range(2):
        selector.begin_episode(s)
    selector.reference = torch.full_like(selector.reference, 1e-12)
    states = np.stack([np.linspace(-1, 1, OBS),
                       np.linspace(-1, 1, OBS)]).astype(np.float32)
    chunks = selector.select(states, [0, 1])
    assert chunks.shape == (2, CL, ACT)
    for s in range(2):
        stats = selector.statistics.pop(s)
        assert stats['select/tree_grown_frac'] == 1.0
        assert stats['select/reach_max'] == 0.0
        assert stats['select/reach_picked'] == 0.0
        assert stats['select/bonus_over_spread'] == pytest.approx(0.0, abs=1e-9)
        assert stats['select/pick_changed'] == 0.0
        assert 'select/trusted_frac_d2' not in stats


# --------------------------------------------------------------------- A7
# Deterministic fakes, in both engines' interfaces, driving the same math.

class OldPathModel:
    def __init__(self):
        self.q_mode = 'step'

    def encode(self, obs):
        return obs.clone()

    def imagine_chunk(self, z, chunk_actions):
        shift = torch.zeros_like(z)
        shift[:, 0] = chunk_actions[:, 0, 0]
        return z + shift, torch.zeros(z.shape[0])


class OldPathMemory:
    typical_distance = 1.0

    def unvisitedness(self, latents):
        return latents[:, 0].clamp_min(0.0)

    def add_online(self, obs, latent):
        pass

    def refresh(self, encode, generator=None):
        pass


class OldPathProposer:
    def __init__(self, chunk_dim):
        self.chunk_dim = chunk_dim

    def propose(self, latents, generator):
        out = torch.zeros(latents.shape[0], self.chunk_dim)
        out[:, 0] = 0.5
        return out


class OldPathPolicy:
    def noise(self, batch):
        return torch.randn(batch, CHUNK_DIM)

    def sample_chunk(self, feat_n, noises=None):
        out = torch.zeros(feat_n.shape[0], CHUNK_DIM)
        out[0, 0] = 0.6
        out[1, 0] = 0.5
        return out

    def compute_flow_actions(self, feat_n, noises):
        return torch.clamp(0.5 * noises + 0.01 * feat_n[:, :1], -1.0, 1.0)

    def critic(self, feat_n, cands):
        q = torch.zeros(cands.shape[0], 1)
        return torch.stack([q, q], dim=0)

    def _agg(self, qs):
        return qs.mean(0)


class FastPathModel:
    num_q = 2

    def encode(self, obs, seed_indices=None, params=None):
        return obs.clone()

    def imagine_chunk(self, z, chunk_actions, seed_indices=None):
        shift = torch.zeros_like(z)
        shift[:, :, 0] = chunk_actions[:, :, 0, 0]
        return z + shift, torch.zeros(z.shape[:2])

    def value_estimate(self, z, eps, idx, seed_indices=None):
        return torch.zeros(z.shape[0], 1, 1)


class FastPathMemory:
    def __init__(self, num_seeds):
        self.typical_distance = np.ones(num_seeds)

    def unvisitedness(self, latents, seed_indices):
        return latents[:, :, 0].clamp_min(0.0)

    def add_online(self, seed_index, obs, latent):
        pass

    def refresh(self, encode, seed_indices, generators):
        pass


class FastPathProposer:
    def propose(self, latents, noise, seed_indices=None):
        out = torch.zeros(*latents.shape[:2], CHUNK_DIM)
        out[:, :, 0] = 0.5
        return out


class FastPathAgent:
    """ The agent surface FastTreeSelector touches, deterministic: two root
        candidates per seed with identical critic scores. """

    def __init__(self, seeds):
        self.seeds = list(seeds)
        self.num_seeds = len(self.seeds)
        self.device = DEVICE
        self.chunk_len = CL
        self.action_dim = ACT
        self.chunk_dim = CHUNK_DIM
        self.critic_params = {}

    def score_candidates(self, feat, n, noises=None, source='actor',
                         seed_indices=None):
        M = feat.shape[0]
        cands = torch.zeros(M, n, CHUNK_DIM)
        cands[:, 0, 0] = 0.6
        cands[:, 1, 0] = 0.5
        score = torch.zeros(M, n)
        qs = torch.zeros(M, 2, n, 1)
        return cands, qs, score

    def sliced(self, params, seed_indices):
        return params

    def _critic_fn(self, params, feat, chunks):
        return torch.zeros(feat.shape[0], 2, chunks.shape[1], 1)

    def _agg(self, qs):
        return qs.mean(1)


def test_a7_backup_and_carry_old_vs_new():
    tree = tree_cfg(depth=3, beam=1, branch=1, root_bc=0, trust_cap=2.0,
                    reach_cap=10.0, min_amount=0.05)
    state = np.zeros(OBS, dtype=np.float32)

    old = TreeSelector(OldPathModel(), OldPathPolicy(), ACT, CL, 2, 1.0,
                       DEVICE, tree=tree, proposer=OldPathProposer(CHUNK_DIM),
                       memory=OldPathMemory(), bandit=None, seed=0)
    old.begin_episode()
    old.reference = [1.0, 1.0, 1.0]
    chunk_old = old.select(state)
    stats_old = old.pop_stats()

    seeds = [0, 1, 2]
    new = FastTreeSelector(FastPathAgent(seeds), FastPathModel(),
                           FastPathProposer(), FastPathMemory(3), 2, 1.0,
                           tree, bandits=None)
    for s in range(3):
        new.begin_episode(s)
    new.reference = torch.ones_like(new.reference)
    states = np.stack([state] * 3)
    chunks_new = new.select(states, [0, 1, 2])

    for s in range(3):
        stats = new.statistics.pop(s)
        for key in ('select/reach_picked', 'select/reach_max',
                    'select/reach_mean', 'select/best_depth_picked',
                    'select/tree_grown_frac', 'select/pick_changed'):
            assert stats[key] == pytest.approx(stats_old[key]), key
        assert np.array_equal(chunks_new[s], chunk_old)
        assert new.carried[s] is not None
        assert float(new.carried[s][0]) == pytest.approx(float(old.carried[0]))
    # the old hand calculation still holds
    assert stats_old['select/reach_picked'] == pytest.approx(1.6)
    assert stats_old['select/best_depth_picked'] == 3.0
    assert chunk_old[0, 0] == pytest.approx(0.6)


# --------------------------------------------------------------------- A8

def make_old_switch(gamma=0.9, **sw_over):
    tree = tree_cfg(depth=1, root_bc=0, beta=1.0, min_amount=1e9)
    sel = TreeSwitchSelector(OldPathModel(), OldPathPolicy(), ACT, CL, 2,
                             gamma, DEVICE, tree=tree,
                             proposer=OldPathProposer(CHUNK_DIM),
                             memory=OldPathMemory(), bandit=None, seed=0,
                             switch=switch_cfg(**sw_over))
    sel.begin_episode()
    return sel


def make_new_switch(gamma=0.9, num_seeds=3, **sw_over):
    tree = tree_cfg(depth=1, root_bc=0, beta=1.0, min_amount=1e9)
    seeds = list(range(num_seeds))
    sel = FastTreeSwitchSelector(FastPathAgent(seeds), FastPathModel(),
                                 FastPathProposer(), FastPathMemory(num_seeds),
                                 2, gamma, tree, bandits=None,
                                 switch=switch_cfg(**sw_over))
    for s in range(num_seeds):
        sel.begin_episode(s)
    return sel


SWITCH_KEYS = ('select/switch_stuck', 'select/switch_expected_progress',
               'select/switch_broken_promise',
               'select/switch_low_progress_rank',
               'select/switch_broken_promise_rank',
               'select/switch_negative_progress_frac')


def run_switch_script(old, new, script, seed_index=1):
    """ Drive both engines through the same (reward | decision values)
        script and return (old stats, new stats for seed_index, old amounts,
        new amounts). """
    amounts_old, amounts_new = [], []
    num_seeds = new.num_seeds
    for kind, payload in script:
        if kind == 'reward':
            old._observe_reward(payload)
            rewards = np.zeros(num_seeds)
            rewards[seed_index] = payload
            new._observe_rewards(rewards)
        else:
            crit = torch.tensor([payload, payload - 1.0])
            amounts_old.append(old.explore_amount(crit))
            amounts_new.append(new.explore_amount(seed_index, crit))
    return (old.pop_stats(), new.statistics.pop(seed_index), amounts_old,
            amounts_new)


def test_a8_switch_old_vs_new_scripted():
    script = [('decide', -4.0), ('reward', -1.0), ('decide', -6.0),
              ('reward', -2.0), ('decide', -7.0), ('reward', -1.5),
              ('decide', -6.5), ('reward', -0.5), ('decide', -5.0)]
    old = make_old_switch(gamma=0.9, lookback_chunks=2)
    new = make_new_switch(gamma=0.9, lookback_chunks=2)
    stats_old, stats_new, amounts_old, amounts_new = run_switch_script(
        old, new, script)
    for key in SWITCH_KEYS:
        assert stats_new[key] == pytest.approx(stats_old[key]), key
    assert amounts_new == pytest.approx(amounts_old)


def test_a8_expected_progress_zero():
    gamma = 0.9
    new = make_new_switch(gamma=gamma)
    crit = torch.tensor([-5.0, -10.0])
    new.explore_amount(1, crit)
    rewards = np.zeros(3)
    rewards[1] = -5.0 * (1 - gamma)
    new._observe_rewards(rewards)
    new.explore_amount(1, crit)
    stats = new.statistics.pop(1)
    assert stats['select/switch_expected_progress'] == pytest.approx(0.0,
                                                                     abs=1e-9)


def test_a8_rank_conventions():
    new = make_new_switch(gamma=0.9)
    new._progress_window[1] = [1.0, 2.0, 3.0]
    new._promise_window[1] = [0.0, 0.0, 0.0]
    rewards = np.zeros(3)
    new._observe_rewards(rewards)
    new._decisions[1] = []
    new.explore_amount(1, torch.tensor([2.0, 0.0]))
    stats = new.statistics.pop(1)
    assert stats['select/switch_low_progress_rank'] == pytest.approx(1 / 3)
    assert stats['select/switch_broken_promise_rank'] == pytest.approx(0.0)


def test_a8_constant_signal_respects_bandit_arm():
    new = make_new_switch(gamma=0.9, signal='constant', constant_stuck=0.5,
                          min_history=0)
    new.bandits = [EpisodeBandit(4, 1.0) for _ in range(3)]
    new.bandits[1].arm = 0
    rewards = np.zeros(3)
    rewards[1] = -1.0
    new._observe_rewards(rewards)
    assert new.explore_amount(1, torch.tensor([0.0, -1.0])) == 0.0
    new.bandits[1].arm = 1
    new._observe_rewards(rewards)
    assert new.explore_amount(1, torch.tensor([0.0, -1.0])) == pytest.approx(0.5)


# ------------------------------------------------------- bandit unchanged

def test_bandit_untried_first_then_ucb():
    bandit = EpisodeBandit(window=40, c=1.0)
    assert bandit.choose() == 0
    bandit.report(-100.0)
    assert bandit.choose() == 1
    bandit.report(0.0)
    assert bandit.choose() == 1


# --------------------------------------------------------------------- A9

def test_a9_checkpoint_roundtrip_old_and_new():
    """ Old model checkpoints load into the fast model; the fast model's
        per-seed checkpoint loads into the old TDMPC2Model bit for bit. """
    old = TDMPC2Model(OBS, ACT, DEVICE, tiny_tdmpc_cfg(), 0.99, num_dyn=4,
                      chunk_len=CL)
    new = tiny_model([0, 1])
    new.load_state_dict_all(1, old.state_dict_all())
    back = new.state_dict_all(1)
    for name, tensor in old.state_dict_all()['net'].items():
        assert torch.equal(tensor, back['net'][name]), name
    old2 = TDMPC2Model(OBS, ACT, DEVICE, tiny_tdmpc_cfg(), 0.99, num_dyn=4,
                       chunk_len=CL)
    old2.load_state_dict_all(back)
    z, dis = old2.imagine_chunk(old2.encode(torch.zeros(2, OBS)),
                                torch.zeros(2, CL, ACT))
    assert z.shape == (2, 16) and dis.shape == (2,)

    old_proposer = ChunkProposer(16, CHUNK_DIM, DEVICE, hidden=16, lr=3e-4)
    new_proposer = FastProposer([0, 1], 16, CHUNK_DIM, DEVICE, hidden=16,
                                lr=3e-4)
    new_proposer.load_state_dict(0, old_proposer.state_dict())
    back = new_proposer.state_dict(0)
    for name, tensor in old_proposer.state_dict().items():
        assert torch.equal(tensor, back[name]), name
    # the forwards agree on the loaded seed
    g = torch.Generator().manual_seed(5)
    latents = torch.randn(4, 16, generator=g)
    noise = torch.randn(4, CHUNK_DIM, generator=g)
    old_out = old_proposer.net(latents, noise)
    new_out = new_proposer._forward(
        {k: v[:1].detach() for k, v in new_proposer.params.items()},
        latents.unsqueeze(0), noise.unsqueeze(0))[0]
    assert torch.allclose(old_out, new_out, atol=1e-6)


# --------------------------------------------------------------------- T2

def test_t2_beta_zero_grows_no_tree():
    seeds = [0, 1]
    agent = tiny_agent(seeds)
    model = tiny_model(seeds)
    selector = fast_tree_selector(agent, model, tree=tree_cfg(beta=0.0))
    for s in range(2):
        selector.begin_episode(s)
    states = np.stack([np.linspace(-1, 1, OBS)] * 2).astype(np.float32)
    for _ in range(3):
        selector.select(states, [0, 1])
    for s in range(2):
        stats = selector.statistics.pop(s)
        assert stats['select/tree_grown_frac'] == 0.0
        assert 'select/reach_picked' not in stats
        assert selector.carried[s] is None


def test_t2_eval_never_grows_a_tree():
    seeds = [0]
    agent = tiny_agent(seeds)
    model = tiny_model(seeds)
    selector = fast_tree_selector(agent, model,
                                  tree=tree_cfg(beta=1.0, min_amount=0.05))
    selector.begin_episode(0)
    selector.reference = torch.ones_like(selector.reference)
    states = np.linspace(-1, 1, OBS).astype(np.float32).reshape(1, -1)
    selector.select(states, [0], eval_mode=True)
    stats = selector.statistics.pop(0)
    assert stats['select/eval_tree_grown'] == 0.0
    assert 'select/tree_grown_frac' not in stats
    assert selector.carried[0] is None

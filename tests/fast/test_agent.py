""" Checks S1 and S2: single-seed equivalence of the stacked agent against
    the old ChunkAgent, and seed independence (no leak through losses,
    gradients, optimizer steps or per-seed gradient clipping). """

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pytest
import torch

from sac_chunked.sac_chunk_agent import ChunkAgent
from fast.agent import FastChunkAgent, clip_gradients_per_seed

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OBS, ACT, CL = 7, 3, 5
D = ACT * CL
B = 16
HID, LAYERS = 32, 2
LR, TAU, ALPHA, FLOW = 3e-4, 0.005, 300.0, 10


def old_agent():
    return ChunkAgent(repr_dim=OBS, action_dim=ACT, chunk_len=CL,
                      device=DEVICE, lr=LR, hidden_dim=HID, num_layers=LAYERS,
                      critic_target_tau=TAU, ensemble=2, alpha=ALPHA,
                      flow_steps=FLOW, q_agg='mean', compile_nets=False)


def new_agent(seeds):
    return FastChunkAgent(seeds, repr_dim=OBS, action_dim=ACT, chunk_len=CL,
                          device=DEVICE, lr=LR, hidden_dim=HID,
                          num_layers=LAYERS, critic_target_tau=TAU,
                          ensemble=2, alpha=ALPHA, flow_steps=FLOW,
                          q_agg='mean')


def copy_old_into_new(old, new, seed_index):
    new.load_state_dict_all(seed_index, {
        'actor_bc_flow': old.actor_bc_flow.state_dict(),
        'actor_onestep_flow': old.actor_onestep_flow.state_dict(),
        'critic': old.critic.state_dict(),
        'critic_target': old.critic_target.state_dict(),
    })


def make_batch(rng, batched=False, seeds=1):
    def t(a):
        a = torch.as_tensor(a, device=DEVICE).float()
        return a if batched else a[0]
    feat = t(rng.normal(size=(seeds, B, OBS)).astype(np.float32))
    chunk = t(rng.uniform(-1, 1, size=(seeds, B, D)).astype(np.float32))
    target_q = t(rng.normal(size=(seeds, B, 1)).astype(np.float32))
    valid = t(np.ones((seeds, B, 1), dtype=np.float32))
    step_valid = t(np.ones((seeds, B, CL), dtype=np.float32))
    return feat, chunk, target_q, valid, step_valid


def draw_update_randomness(seed, seeds=1, batched=False):
    """ Exactly the draws the old update() makes internally, in its order
        and shapes (z0, t, distillation noises), reproduced by seeding the
        global generator the same way. """
    out = []
    for s in range(seeds):
        torch.manual_seed(seed + s)
        z0 = torch.randn(B, D, device=DEVICE)
        t_rand = torch.rand(B, 1, device=DEVICE)
        noises = torch.randn(B, D, device=DEVICE)
        out.append((z0, t_rand, noises))
    stacked = tuple(torch.stack(x) for x in zip(*out))
    return stacked if batched else tuple(x[0] for x in stacked)


def relative_difference(a, b):
    """ Largest absolute difference, relative to the tensor's own largest
        magnitude. (A per-element relative difference is dominated by
        float32 reduction-order noise on near-zero elements, where the two
        engines' kernels legitimately differ; this is the brief's "1e-5
        relative" read against the tensor's scale.) """
    a = a.detach().reshape(-1)
    b = b.detach().reshape(-1)
    scale = torch.maximum(a.abs().max(), b.abs().max()).clamp_min(1e-8)
    return float((a - b).abs().max() / scale)


def old_update_with_seed(old, batch, seed):
    feat, chunk, target_q, valid, step_valid = batch
    torch.manual_seed(seed)
    return old.update(feat, chunk, target_q, valid, bc_feat=feat,
                      bc_chunk=chunk, bc_valid=step_valid, metrics_on=True)


def new_update_with_seed(new, batch, seed, seeds=1):
    feat, chunk, target_q, valid, step_valid = batch
    z0, t_rand, noises = draw_update_randomness(seed, seeds=seeds, batched=True)
    return new.update(feat, chunk, target_q, valid, bc_feat=feat,
                      bc_chunk=chunk, bc_valid=step_valid, flow_noise=z0,
                      flow_time=t_rand, distill_noise=noises)


def gather_old_params(old):
    out = {}
    for prefix, module in (('bc', old.actor_bc_flow),
                           ('one', old.actor_onestep_flow),
                           ('critic', old.critic),
                           ('target', old.critic_target)):
        for name, p in module.state_dict().items():
            out[f'{prefix}.{name}'] = p.detach().clone()
    return out


def gather_new_params(new, s):
    out = {}
    for prefix, params in (('bc', new.actor_bc_flow_params),
                           ('one', new.actor_onestep_flow_params),
                           ('critic', new.critic_params),
                           ('target', new.critic_target_params)):
        for name, p in params.items():
            out[f'{prefix}.{name}'] = p[s].detach().clone()
    return out


# -------------------------------------------------------------------- S1

def test_s1_one_update_losses_gradients_parameters():
    torch.manual_seed(0)
    old = old_agent()
    new = new_agent([0])
    copy_old_into_new(old, new, 0)
    rng = np.random.default_rng(0)
    batch_old = make_batch(rng, batched=False)
    rng = np.random.default_rng(0)
    batch_new = make_batch(rng, batched=True)

    old_metrics = old_update_with_seed(old, batch_old, seed=1234)
    new_metrics = new_update_with_seed(new, batch_new, seed=1234)

    # losses
    for key in ('critic_loss', 'actor_loss', 'bc_flow_loss', 'distill_loss'):
        d = abs(float(new_metrics[key][0]) - old_metrics[key]) / \
            max(abs(old_metrics[key]), 1e-8)
        assert d < 1e-5, (key, d)

    # gradients: old keeps .grad after its step; compare against the
    # stacked gradients, name by name
    worst = 0.0
    for (prefix, module, params) in (
            ('bc', old.actor_bc_flow, new.actor_bc_flow_params),
            ('one', old.actor_onestep_flow, new.actor_onestep_flow_params),
            ('critic', old.critic, new.critic_params)):
        named = dict(module.named_parameters())
        for name, stacked in params.items():
            worst = max(worst, relative_difference(named[name].grad,
                                                   stacked.grad[0]))
    assert worst < 1e-5, f'largest gradient difference {worst}'

    # post-update parameters (both optimizers stepped once)
    old_p = gather_old_params(old)
    new_p = gather_new_params(new, 0)
    worst = max(relative_difference(old_p[k], new_p[k]) for k in old_p)
    assert worst < 1e-5, f'largest parameter difference {worst}'


def test_s1_fifty_updates():
    torch.manual_seed(0)
    old = old_agent()
    new = new_agent([0])
    copy_old_into_new(old, new, 0)
    for step in range(50):
        rng = np.random.default_rng(step)
        batch_old = make_batch(rng, batched=False)
        rng = np.random.default_rng(step)
        batch_new = make_batch(rng, batched=True)
        old_update_with_seed(old, batch_old, seed=step)
        new_update_with_seed(new, batch_new, seed=step)
        old.update_target()
        new.update_target()
    old_p = gather_old_params(old)
    new_p = gather_new_params(new, 0)
    worst = max(relative_difference(old_p[k], new_p[k]) for k in old_p)
    assert worst < 1e-4, f'largest parameter difference after 50 updates {worst}'
    print(f'S1 fifty-update largest parameter difference: {worst:.3e}')


def test_s1_acting_and_best_of_16():
    torch.manual_seed(3)
    old = old_agent()
    new = new_agent([0])
    copy_old_into_new(old, new, 0)
    state = torch.randn(1, OBS, device=DEVICE)
    torch.manual_seed(77)
    noises_old = torch.randn(16, D, device=DEVICE)
    # old selector path: candidates, scores, pick
    old_cands = old.sample_chunk(state.repeat(16, 1), noises_old)
    old_qs = old.critic(state.repeat(16, 1), old_cands)
    old_score = old._agg(old_qs).squeeze(-1)
    old_pick = int(torch.argmax(old_score))
    # new path with the same noise
    cands, qs, score = new.score_candidates(state, 16,
                                            noises=noises_old.unsqueeze(0))
    assert relative_difference(old_cands, cands[0]) < 1e-6
    assert relative_difference(old_score, score[0]) < 1e-6
    chosen, pick = new.act_best_of_n(state, 16, noises=noises_old.unsqueeze(0))
    assert int(pick[0]) == old_pick
    # chunk_target_values with identical noise
    torch.manual_seed(78)
    noise2 = torch.randn(B, D, device=DEVICE)
    feat = torch.randn(B, OBS, device=DEVICE)
    with torch.no_grad():
        old_chunk = old.sample_chunk(feat, noise2)
        old_val = old._agg(old.critic_target(feat, old_chunk))
    new_val = new.chunk_target_values(feat.unsqueeze(0), noises=noise2.unsqueeze(0))
    assert relative_difference(old_val, new_val[0]) < 1e-6


# -------------------------------------------------------------------- S2

def test_s2_three_seeds_match_single_seed_agents():
    torch.manual_seed(1)
    olds = [old_agent() for _ in range(3)]
    new = new_agent([0, 1, 2])
    for s, old in enumerate(olds):
        copy_old_into_new(old, new, s)

    rng = np.random.default_rng(9)
    batch3 = make_batch(rng, batched=True, seeds=3)
    new_update_with_seed(new, batch3, seed=500, seeds=3)
    for s, old in enumerate(olds):
        batch1 = tuple(x[s] for x in batch3)
        old_update_with_seed(old, batch1, seed=500 + s)
        old_p = gather_old_params(old)
        new_p = gather_new_params(new, s)
        worst = max(relative_difference(old_p[k], new_p[k]) for k in old_p)
        assert worst < 1e-5, f'seed {s}: largest parameter difference {worst}'


def test_s2_perturbing_one_seed_leaves_others_bit_identical():
    def run(perturb):
        torch.manual_seed(2)
        new = new_agent([0, 1, 2])
        rng = np.random.default_rng(11)
        batch = list(make_batch(rng, batched=True, seeds=3))
        if perturb:
            batch[0] = batch[0].clone()
            batch[0][1] += 3.0                      # only seed 1's features
        new_update_with_seed(new, tuple(batch), seed=600, seeds=3)
        return new

    a = run(False)
    b = run(True)
    for s in (0, 2):
        pa, pb = gather_new_params(a, s), gather_new_params(b, s)
        for k in pa:
            assert torch.equal(pa[k], pb[k]), f'seed {s} leaked through {k}'
    p1a, p1b = gather_new_params(a, 1), gather_new_params(b, 1)
    assert any(not torch.equal(p1a[k], p1b[k]) for k in p1a), \
        'the perturbation did nothing at all'


def test_s2_per_seed_gradient_clipping():
    """ clip_gradients_per_seed must match torch's clip_grad_norm_ per seed
        and never couple seeds: seed 1 gets a huge gradient, seeds 0 and 2
        keep theirs bit-identical. """
    torch.manual_seed(4)
    stacked = [torch.nn.Parameter(torch.randn(3, 5, 4)),
               torch.nn.Parameter(torch.randn(3, 7))]
    grads = [torch.randn_like(p) for p in stacked]
    grads[0][1] *= 1e6                              # seed 1's gradients explode
    grads[1][1] *= 1e6
    for p, g in zip(stacked, grads):
        p.grad = g.clone()
    norms = clip_gradients_per_seed(stacked, max_norm=1.0)
    # reference: torch's own clipping per seed on copies
    for s in range(3):
        ref = [g[s].clone() for g in grads]
        params = [torch.nn.Parameter(torch.zeros_like(r)) for r in ref]
        for p, r in zip(params, ref):
            p.grad = r
        ref_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        assert abs(float(ref_norm) - float(norms[s])) / float(ref_norm) < 1e-6
        for p, stacked_p in zip(params, stacked):
            assert torch.allclose(p.grad, stacked_p.grad[s], atol=0, rtol=1e-6), \
                f'seed {s} clip differs from torch'
    # seeds 0 and 2 were below the cap only if their norms were < 1; with
    # random gradients they exceed 1, so instead check independence: rerun
    # without the explosion and compare seed 0 and 2 scaled gradients
    for p, g in zip(stacked, grads):
        p.grad = g.clone()
        p.grad[1] = g[1] / 1e6                      # undo the explosion
    norms2 = clip_gradients_per_seed(stacked, max_norm=1.0)
    assert float((norms2[0] - norms[0]).abs()) == 0.0
    assert float((norms2[2] - norms[2]).abs()) == 0.0


# ------------------------------------------------- S2 for the world model

def _world_model(seeds, num_dyn=4, grad_clip_norm=20.0):
    import elements
    from fast.tree import FastWorldModel
    cfg = elements.Config(dict(
        horizon=3, latent_dim=16, mlp_dim=16, enc_dim=16, enc_layers=2,
        simnorm_dim=8, num_q=2, dropout=0.01, num_bins=11, vmin=-10.0,
        vmax=10.0, num_dyn=num_dyn, lr=3e-4, enc_lr_scale=0.3, tau=0.01,
        rho=0.5, consistency_coef=20.0, reward_coef=0.1, value_coef=0.1,
        entropy_coef=1e-4, grad_clip_norm=grad_clip_norm, q_mode='step',
        chunk_boot_agg='mean', compile_nets=False))
    return FastWorldModel(seeds, OBS, ACT, DEVICE, cfg, 0.99, num_dyn=num_dyn,
                          chunk_len=CL)


def _model_windows(rng, seeds, batch, horizon, reward_scale=None):
    def t(a):
        return torch.as_tensor(a, device=DEVICE).float()
    reward = rng.normal(size=(seeds, batch, horizon, 1)).astype(np.float32)
    if reward_scale is not None:
        reward = reward * np.asarray(reward_scale, dtype=np.float32) \
            .reshape(seeds, 1, 1, 1)
    return {
        'obs': t(rng.normal(size=(seeds, batch, horizon, OBS))),
        'next_obs': t(rng.normal(size=(seeds, batch, horizon, OBS))),
        'action': t(rng.uniform(-1, 1, size=(seeds, batch, horizon, ACT))),
        'reward': t(reward),
        'mask': t(np.ones((seeds, batch, horizon, 1))),
        'valid': t(np.ones((seeds, batch, horizon, 1))),
    }


def test_world_model_three_seeds_equal_three_singles():
    """ Each seed of a 3-seed world-model update equals a 1-seed update of
        that seed alone with the same inputs. """
    B = 8
    rng = np.random.default_rng(0)
    windows = _model_windows(rng, 3, B, 3)
    stacked = _world_model([0, 1, 2])
    randomness = stacked.draw_update_randomness(B)
    metrics = stacked.update(windows, *randomness)
    for seed_position, seed in enumerate((0, 1, 2)):
        single = _world_model([seed])
        single_windows = {k: v[seed_position:seed_position + 1]
                          for k, v in windows.items()}
        single_random = tuple(r[seed_position:seed_position + 1]
                              for r in randomness)
        single_metrics = single.update(single_windows, *single_random)
        for key in ('loss_total', 'loss_consistency', 'loss_reward',
                    'loss_value', 'loss_pi', 'grad_norm'):
            assert abs(float(metrics[key][seed_position])
                       - float(single_metrics[key][0])) <= \
                1e-5 * max(1.0, abs(float(single_metrics[key][0]))), key
        for name, tensor in stacked.params.items():
            assert relative_difference(tensor[seed_position],
                                       single.params[name][0]) <= 1e-5, name


def test_world_model_clipping_does_not_leak_between_seeds():
    """ Clipping actually triggered (a clip norm far below the natural
        gradient norms, so every seed's scale factor is active), with seed
        1's batch perturbed: seeds 0 and 2 must be bit-identical to the
        unperturbed run. The two-hot losses saturate for huge rewards, so
        the perturbation changes seed 1's gradient rather than exploding
        it; the clip being ACTIVE is what could couple the seeds. """
    B = 8
    rng = np.random.default_rng(1)
    windows = _model_windows(rng, 3, B, 3)
    rng = np.random.default_rng(1)
    exploded = _model_windows(rng, 3, B, 3, reward_scale=[1.0, 1e6, 1.0])
    assert torch.equal(windows['obs'], exploded['obs'])

    model_a = _world_model([0, 1, 2], grad_clip_norm=0.05)
    randomness = model_a.draw_update_randomness(B)
    metrics_a = model_a.update(windows, *randomness)

    model_b = _world_model([0, 1, 2], grad_clip_norm=0.05)   # identical init
    metrics_b = model_b.update(exploded, *randomness)

    # clipping was active for every seed, and seed 1's gradient changed
    assert (metrics_a['grad_norm'] > 0.05).all()
    assert (metrics_b['grad_norm'] > 0.05).all()
    assert float(metrics_b['grad_norm'][1]) != float(metrics_a['grad_norm'][1])
    seed1_differs = False
    for name, tensor in model_a.params.items():
        for seed_position in (0, 2):
            assert torch.equal(tensor[seed_position],
                               model_b.params[name][seed_position]), \
                (name, seed_position)
        if tensor.requires_grad and \
                not torch.equal(tensor[1], model_b.params[name][1]):
            seed1_differs = True
    # (per-tensor difference is not guaranteed: Adam's first step is nearly
    # sign-based, so a tensor whose gradient only changed magnitude can land
    # on the same values -- but the perturbation must show up somewhere)
    assert seed1_differs

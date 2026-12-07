""" Check C1: S1-style equivalence still holds when the whole update step
    (sample -> targets -> losses -> backward -> optimizer -> target update)
    runs as one compiled function, against the old engine's exact
    agent_update sequence on identical data, indices and noise. """

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent))

import numpy as np
import torch

from sac_chunked.replay import ChunkTransitionReplay
from sac_chunked.sac_chunk_agent import ChunkAgent
from sac_chunked.chunk_utils import pool_chunk_np, step_valid_np
from fast.agent import FastChunkAgent
from fast.replay import FastChunkReplay
from fast.step import FastUpdateStep

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OBS, ACT, CL = 6, 3, 5
D = ACT * CL
B = 16
GAMMA = 0.99
GAMMA_H = GAMMA ** CL


def synthetic_dataset(n=400, seed=0, episode_len=25):
    rng = np.random.default_rng(seed)
    terminals = np.zeros(n, dtype=np.float32)
    terminals[episode_len - 1::episode_len] = 1.0
    terminals[-1] = 1.0
    return dict(
        observations=rng.normal(size=(n, OBS)).astype(np.float32),
        actions=rng.uniform(-1, 1, size=(n, ACT)).astype(np.float32),
        rewards=rng.normal(size=(n,)).astype(np.float32),
        next_observations=rng.normal(size=(n, OBS)).astype(np.float32),
        terminals=terminals,
        masks=(1.0 - terminals).astype(np.float32),
    )


def old_batch_with_starts(buf, starts):
    h = buf.chunk_len
    window = starts[:, None] + np.arange(h)
    chunk_reward, chunk_mask, valid = pool_chunk_np(
        buf.reward[window, 0], buf.mask[window, 0], buf.terminal[window, 0], GAMMA)
    to = lambda x: torch.as_tensor(x, device=DEVICE).float()
    return (to(buf.obs[starts]),
            to(buf.action[window].reshape(len(starts), h * buf.action_dim)),
            to(chunk_reward), to(chunk_mask), to(valid),
            to(step_valid_np(buf.terminal[window, 0])),
            to(buf.next_obs[window[:, -1]]))


def draw_step_noise(step_seed):
    """ The old step's draw order under one seeding: bootstrap noise (the
        target computation runs first), then the update's z0, t and
        distillation noise. """
    torch.manual_seed(step_seed)
    target_noise = torch.randn(B, D, device=DEVICE)
    z0 = torch.randn(B, D, device=DEVICE)
    t_rand = torch.rand(B, 1, device=DEVICE)
    distill = torch.randn(B, D, device=DEVICE)
    return target_noise, z0, t_rand, distill


def old_full_step(old, buf, starts, step_seed):
    batch = old_batch_with_starts(buf, starts)
    obs, chunks, reward, mask, valid, step_valid, next_obs = batch
    target_noise, z0, t_rand, distill = draw_step_noise(step_seed)
    with torch.no_grad():
        next_chunk = old.sample_chunk(next_obs, target_noise)
        boot = old._agg(old.critic_target(next_obs, next_chunk))
        targets = reward + GAMMA_H * mask * boot
    # feed the update the same z0 / t / distillation noise by reseeding so
    # its internal draws reproduce them (same order, shapes, device)
    torch.manual_seed(step_seed)
    _ = torch.randn(B, D, device=DEVICE)          # the bootstrap draw, consumed
    old.update(obs, chunks, targets, valid, bc_feat=obs, bc_chunk=chunks,
               bc_valid=step_valid, metrics_on=False)
    old.update_target()


def build_pair():
    torch.manual_seed(0)
    old = ChunkAgent(repr_dim=OBS, action_dim=ACT, chunk_len=CL, device=DEVICE,
                     lr=3e-4, hidden_dim=32, num_layers=2,
                     critic_target_tau=0.005, ensemble=2, alpha=300.0,
                     flow_steps=10, q_agg='mean', compile_nets=False)
    new = FastChunkAgent([0], repr_dim=OBS, action_dim=ACT, chunk_len=CL,
                         device=DEVICE, lr=3e-4, hidden_dim=32, num_layers=2,
                         critic_target_tau=0.005, ensemble=2, alpha=300.0,
                         flow_steps=10, q_agg='mean')
    new.load_state_dict_all(0, {
        'actor_bc_flow': old.actor_bc_flow.state_dict(),
        'actor_onestep_flow': old.actor_onestep_flow.state_dict(),
        'critic': old.critic.state_dict(),
        'critic_target': old.critic_target.state_dict(),
    })
    dataset = synthetic_dataset()
    old_buf = ChunkTransitionReplay(OBS, ACT, CL, capacity=1000)
    old_buf.seed_from_offline(dataset)
    new_buf = FastChunkReplay(1, OBS, ACT, CL, DEVICE, capacity=1000)
    new_buf.seed_from_offline(dataset)
    return old, new, old_buf, new_buf


def worst_parameter_difference(old, new):
    worst = 0.0
    for module, params in ((old.actor_bc_flow, new.actor_bc_flow_params),
                           (old.actor_onestep_flow, new.actor_onestep_flow_params),
                           (old.critic, new.critic_params),
                           (old.critic_target, new.critic_target_params)):
        state = module.state_dict()
        for name, stacked in params.items():
            a, b = state[name].reshape(-1), stacked[0].detach().reshape(-1)
            scale = torch.maximum(a.abs().max(), b.abs().max()).clamp_min(1e-8)
            worst = max(worst, float((a - b).abs().max() / scale))
    return worst


def run_c1(compile_mode, steps, tolerance):
    old, new, old_buf, new_buf = build_pair()
    step = FastUpdateStep(new, new_buf, B, GAMMA, compile_mode=compile_mode)
    rng = np.random.default_rng(42)
    worst = 0.0
    for k in range(steps):
        starts = rng.integers(0, 400 - CL + 1, size=B)
        old_full_step(old, old_buf, starts, step_seed=9000 + k)
        target_noise, z0, t_rand, distill = draw_step_noise(9000 + k)
        starts_t = torch.as_tensor(starts[None], device=DEVICE)
        step._compiled(starts_t, z0[None], t_rand[None], distill[None],
                       target_noise[None])
        worst = max(worst, worst_parameter_difference(old, new))
    print(f'C1 mode={step.active_mode}: largest parameter difference over '
          f'{steps} steps: {worst:.3e}')
    assert worst < tolerance, worst
    return worst


def test_c1_uncompiled_step_matches_old_engine():
    run_c1('off', steps=10, tolerance=1e-4)


def test_c1_compiled_step_matches_old_engine():
    run_c1('default' if DEVICE.type != 'cuda' else 'reduce-overhead',
           steps=10, tolerance=1e-4)

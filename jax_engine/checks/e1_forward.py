""" E1: every network's forward, PyTorch reference vs the JAX port, from
    IDENTICAL weights (converted) and identical inputs. Pass condition
    (fixed by the brief): max absolute difference below 1e-5 relative to the
    output scale, for every network; the worst network is reported.

    Also asserts the converter round-trips exactly (torch -> jax -> torch
    bitwise equal), and that torch in this venv is CPU-only.

    Run inside the JAX venv:
        /workspace/jax_venv/bin/python jax_engine/checks/e1_forward.py
"""

import os
import pathlib
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import jax

jax.config.update('jax_default_matmul_precision', 'highest')

import jax.numpy as jnp
import numpy as np
import torch

from jax_engine import convert as cv
from jax_engine import nets as jn
from sac_chunked.sac_chunk_agent import ChunkAgent
from tdmpc.model import TDMPC2Nets

torch.set_float32_matmul_precision('highest')

B = 32
OBS_DIM = 97          # deliberately unusual, catches transposition bugs
ACTION_DIM = 5
CHUNK_LEN = 5
CHUNK_DIM = ACTION_DIM * CHUNK_LEN
NUM_DYN = 4           # the explore arm's ensemble
TOL = 1e-5


def build_torch():
    torch.manual_seed(0)
    agent = ChunkAgent(OBS_DIM, ACTION_DIM, CHUNK_LEN, 'cpu', lr=3e-4,
                       hidden_dim=512, num_layers=4, critic_target_tau=0.005,
                       ensemble=2, alpha=300.0, flow_steps=10, q_agg='mean',
                       actor_layer_norm=False, critic_layer_norm=True,
                       compile_nets=False)
    agent.train(False)
    nets = TDMPC2Nets(OBS_DIM, ACTION_DIM, latent_dim=512, mlp_dim=512,
                      enc_dim=256, enc_layers=2, simnorm_dim=8, num_q=5,
                      dropout=0.01, num_bins=101, vmin=-10.0, vmax=10.0,
                      num_dyn=NUM_DYN, q_mode='step', chunk_len=CHUNK_LEN)
    nets.eval()
    # The reward head's and Q heads' OUTPUT layers are zero-initialized, so
    # fresh networks output exactly 0 there and the comparison would be
    # vacuous. Randomize them (torch side; the converter carries it over).
    with torch.no_grad():
        nets.reward[-1].weight.normal_(0, 0.02)
        nets.Qs.weights[-1].normal_(0, 0.02)
        nets.Qs_target.weights[-1].normal_(0, 0.02)
    return agent, nets


def check_roundtrip(agent, nets, qc_p, td_p):
    # Fresh networks from a DIFFERENT seed, so the writer must overwrite
    # every tensor for the comparison to pass.
    torch.manual_seed(123)
    agent2 = ChunkAgent(OBS_DIM, ACTION_DIM, CHUNK_LEN, 'cpu', lr=3e-4,
                        hidden_dim=512, num_layers=4,
                        critic_target_tau=0.005, ensemble=2, alpha=300.0,
                        flow_steps=10, q_agg='mean', actor_layer_norm=False,
                        critic_layer_norm=True, compile_nets=False)
    nets2 = TDMPC2Nets(OBS_DIM, ACTION_DIM, latent_dim=512, mlp_dim=512,
                       enc_dim=256, enc_layers=2, simnorm_dim=8, num_q=5,
                       dropout=0.01, num_bins=101, vmin=-10.0, vmax=10.0,
                       num_dyn=NUM_DYN, q_mode='step', chunk_len=CHUNK_LEN)
    for k1, k2 in zip(agent.critic.state_dict().values(),
                      agent2.critic.state_dict().values()):
        if not torch.equal(k1, k2):
            break
    else:
        raise AssertionError('seed-123 networks unexpectedly equal seed-0')
    cv.to_chunk_agent(qc_p, agent2)
    cv.to_tdmpc_nets(td_p, nets2)
    for name, (m1, m2) in {
            'actor_bc_flow': (agent.actor_bc_flow, agent2.actor_bc_flow),
            'actor_onestep_flow': (agent.actor_onestep_flow,
                                   agent2.actor_onestep_flow),
            'critic': (agent.critic, agent2.critic),
            'critic_target': (agent.critic_target, agent2.critic_target),
            'tdmpc_nets': (nets, nets2)}.items():
        s1, s2 = m1.state_dict(), m2.state_dict()
        assert s1.keys() == s2.keys(), name
        for k in s1:
            assert torch.equal(s1[k], s2[k]), f'round-trip mismatch {name}.{k}'
    print('converter round-trip: exact (bitwise) for all networks')


def main():
    print('jax devices:', jax.devices())
    print('torch cuda available:', torch.cuda.is_available())
    assert not torch.cuda.is_available(), \
        'torch in the JAX venv must be CPU-only'

    agent, nets = build_torch()
    qc_p = cv.from_chunk_agent(agent)
    td_p = cv.from_tdmpc_nets(nets)
    check_roundtrip(agent, nets, qc_p, td_p)

    rng = np.random.default_rng(0)
    f32 = lambda *s: rng.standard_normal(s).astype(np.float32)
    feat = f32(B, OBS_DIM)
    chunk = np.clip(f32(B, CHUNK_DIM), -1, 1).astype(np.float32)
    t = rng.uniform(0, 1, (B, 1)).astype(np.float32)
    noise = f32(B, CHUNK_DIM)
    eps = f32(B, ACTION_DIM)
    tt = {k: torch.from_numpy(v) for k, v in
          {'feat': feat, 'chunk': chunk, 't': t, 'noise': noise,
           'eps': eps}.items()}

    rows = []

    def row(name, torch_out, jax_out):
        a = torch_out.detach().numpy()
        b = np.asarray(jax_out)
        assert a.shape == b.shape, (name, a.shape, b.shape)
        scale = max(float(np.abs(a).max()), 1e-8)
        diff = float(np.abs(a - b).max())
        rows.append((name, scale, diff, diff / scale))

    with torch.no_grad():
        # ---- QC networks
        row('qc_actor_bc_flow',
            agent.actor_bc_flow(tt['feat'], tt['chunk'], tt['t']),
            jn.actor_vf_apply(qc_p['actor_bc_flow'], feat, chunk, t))
        row('qc_actor_onestep_flow',
            agent.actor_onestep_flow(tt['feat'], tt['chunk']),
            jn.actor_vf_apply(qc_p['actor_onestep_flow'], feat, chunk))
        row('qc_critic', agent.critic(tt['feat'], tt['chunk']),
            jn.critic_apply(qc_p['critic'], feat, chunk))
        row('qc_critic_target', agent.critic_target(tt['feat'], tt['chunk']),
            jn.critic_apply(qc_p['critic_target'], feat, chunk))
        row('qc_sample_chunk (clamped one-step)',
            agent.sample_chunk(tt['feat'], noises=tt['noise']),
            jnp.clip(jn.actor_vf_apply(qc_p['actor_onestep_flow'], feat,
                                       noise), -1.0, 1.0))

        def jax_flow(p, feat_, noises):
            c = noises
            for i in range(agent.flow_steps):
                ti = jnp.full((c.shape[0], 1), i / agent.flow_steps,
                              dtype=c.dtype)
                c = c + jn.actor_vf_apply(p, feat_, c, ti) / agent.flow_steps
            return jnp.clip(c, -1.0, 1.0)
        row('qc_compute_flow_actions (10 Euler steps)',
            agent.compute_flow_actions(tt['feat'], tt['noise']),
            jax_flow(qc_p['actor_bc_flow'], feat, noise))

        # ---- TD-MPC2 networks
        z_t = nets.encode(torch.from_numpy(feat))
        z = jn.encode(td_p, feat)
        row('td_encoder', z_t, z)
        a1 = torch.from_numpy(np.clip(f32(B, ACTION_DIM), -1, 1)
                              .astype(np.float32))
        row('td_dynamics_next_all', nets.next_all(z_t, a1),
            jn.next_all(td_p, z, np.asarray(a1)))
        row('td_reward_logits', nets.reward_logits(z_t, a1),
            jn.reward_logits(td_p, z, np.asarray(a1)))

        torch.manual_seed(7)   # pin the eps draw inside nets.pi
        mu_t, act_t, lp_t, se_t = nets.pi(z_t)
        # replay the same eps on the JAX side
        torch.manual_seed(7)
        eps_pi = torch.randn(B, ACTION_DIM).numpy()
        mu_j, act_j, lp_j, se_j = jn.pi(td_p, z, eps_pi, ACTION_DIM)
        row('td_pi_mu', mu_t, mu_j)
        row('td_pi_action', act_t, act_j)
        row('td_pi_log_prob', lp_t, lp_j)
        row('td_pi_scaled_entropy', se_t, se_j)

        row('td_q_logits', nets.q_logits(z_t, a1),
            jn.q_logits(td_p, z, np.asarray(a1)))
        row('td_q_logits_target', nets.q_logits(z_t, a1, target=True),
            jn.q_logits(td_p, z, np.asarray(a1), target=True))
        row('td_q_values', nets.q_values(z_t, a1),
            jn.q_values(td_p, z, np.asarray(a1)))
        idx = np.array([1, 3])
        row('td_q_idx_min',
            nets.q_values(z_t, a1, idx=torch.from_numpy(idx)).min(0).values,
            jn.q_values(td_p, z, np.asarray(a1), idx=jnp.asarray(idx)).min(0))
        row('td_q_idx_avg',
            nets.q_values(z_t, a1, idx=torch.from_numpy(idx)).mean(0),
            jn.q_values(td_p, z, np.asarray(a1), idx=jnp.asarray(idx)).mean(0))
        row('td_q_mean_all',
            nets.q_subset(z_t, a1, reduce='mean'),
            jn.q_subset(td_p, z, np.asarray(a1), idx2=None, reduce='mean'))

    print(f'\nE1 forward equivalence, {B} random inputs, float32, '
          f'matmul precision highest:')
    print(f'  {"network":<38} {"out scale":>10} {"max |diff|":>12} '
          f'{"rel diff":>12}')
    worst = max(rows, key=lambda r: r[3])
    for name, scale, diff, rel in rows:
        print(f'  {name:<38} {scale:10.4g} {diff:12.4g} {rel:12.4g}')
    print(f'worst network: {worst[0]} (rel diff {worst[3]:.4g})')
    if worst[3] < TOL:
        print(f'E1 PASSED: every network below {TOL} relative')
        return 0
    print(f'E1 FAILED: {worst[0]} at {worst[3]:.4g} >= {TOL}')
    return 1


if __name__ == '__main__':
    sys.exit(main())

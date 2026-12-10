""" One gate evaluation of one finished run's checkpoint: N episodes in
    one mode of sac_chunked/evaluation_gated.py, written as one JSON.

    Checkpoint: --eval.checkpoint (as evaluate_final.py). Episode e resets
    with eval.reset_seed_base + gate.reset_offset + e; the environment is
    built exactly as evaluate_final.py builds it. When a
    final_eval_full_chunk.json sits next to the checkpoint, its env_name
    and execution_sigma must match the configured ones (the task name has
    been mixed up before; this refuses to run on the wrong task).

      python evaluate_gated.py --eval.checkpoint=RUN/chunk_final.pt \
        --general.env_name=... --noise.execution_sigma=0.10 \
        --gate.mode=gated --gate.margin=0.0 --gate.episodes=50 \
        --gate.reset_offset=100000 --gate.record_gaps=True \
        --gate.out_path=/workspace/gate_eval/calibration/noise0.10_seed1.json
"""

import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import json
import pathlib
import sys

import torch

from sac_chunked.evaluation_gated import run_gated_episodes
from sac_chunked.experiment import build_env, load_config
from sac_chunked.sac_chunk_agent import ChunkAgent


def build_policy(config, obs_dim, action_dim, device):
    chunk = config.chunk
    policy = ChunkAgent(
        repr_dim=obs_dim, action_dim=action_dim, chunk_len=chunk.chunk_len,
        device=device, lr=chunk.lr, hidden_dim=chunk.hidden_dim,
        num_layers=chunk.num_layers,
        critic_target_tau=chunk.critic_target_tau,
        ensemble=chunk.ensemble, alpha=chunk.alpha,
        flow_steps=chunk.flow_steps, q_agg=chunk.q_agg,
        compile_nets=False)
    policy.load_state_dict_all(
        torch.load(config.eval.checkpoint, map_location=device))
    return policy


def main(argv=None):
    folder = pathlib.Path(__file__).resolve().parent
    config = load_config(folder, argv)
    gate = config.gate
    if not config.eval.checkpoint:
        raise ValueError('evaluate_gated.py needs --eval.checkpoint')
    if not gate.out_path:
        raise ValueError('evaluate_gated.py needs --gate.out_path')

    neighbour = pathlib.Path(
        config.eval.checkpoint).parent / 'final_eval_full_chunk.json'
    if neighbour.exists():
        with open(neighbour) as handle:
            existing = json.load(handle)
        if existing['env_name'] != config.general.env_name:
            raise ValueError(
                f'env_name mismatch: configured {config.general.env_name} '
                f'but {neighbour} says {existing["env_name"]}')
        if float(existing['execution_sigma']) != \
                float(config.noise.execution_sigma):
            raise ValueError(
                f'execution_sigma mismatch: configured '
                f'{config.noise.execution_sigma} but {neighbour} says '
                f'{existing["execution_sigma"]}')

    general = config.general.update({'seed_from_offline': False})
    env, _ = build_env(general, config.noise, config.eval.reset_seed_base)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    policy = build_policy(config, obs_dim, action_dim, device)

    episodes_wanted = int(gate.episodes)
    reset_seeds = [int(config.eval.reset_seed_base) + int(gate.reset_offset)
                   + e for e in range(episodes_wanted)]
    episodes = run_gated_episodes(
        env, policy, gate.mode, episodes_wanted, reset_seeds,
        int(gate.candidate_seed_base), margin=float(gate.margin),
        weight=float(gate.weight), record_gaps=bool(gate.record_gaps))
    env.close()

    successes = [e['success'] for e in episodes]
    switches = sum(e['gated_switches'] for e in episodes)
    keeps = sum(e['keep_decisions'] for e in episodes)
    payload = {
        'checkpoint': str(config.eval.checkpoint),
        'env_name': config.general.env_name,
        'execution_sigma': float(config.noise.execution_sigma),
        'seed': int(config.seed),
        'mode': gate.mode,
        'margin': float(gate.margin),
        'weight': float(gate.weight),
        'episodes': episodes_wanted,
        'reset_seed_base': int(config.eval.reset_seed_base),
        'reset_offset': int(gate.reset_offset),
        'candidate_seed_base': int(gate.candidate_seed_base),
        'record_gaps': bool(gate.record_gaps),
        'success_rate': sum(successes) / max(len(successes), 1),
        'mean_return': sum(e['return'] for e in episodes)
        / max(len(episodes), 1),
        'switch_rate': switches / max(switches + keeps, 1),
        'per_episode': episodes,
    }
    out_path = pathlib.Path(gate.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as handle:
        json.dump(payload, handle)
    print(f'{gate.mode} margin={gate.margin} weight={gate.weight}: '
          f'success {payload["success_rate"]:.3f} over {episodes_wanted} '
          f'episodes | switch rate {payload["switch_rate"]:.3f}')
    print(f'Saved: {out_path}')


if __name__ == '__main__':
    main(sys.argv[1:])

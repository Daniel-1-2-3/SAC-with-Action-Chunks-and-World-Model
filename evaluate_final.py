""" The final evaluation of one finished run: load its checkpoint, run
    eval.final_episodes seeded episodes under the run's execution noise,
    and write per-episode successes and returns as JSON for
    analyze_noise_test.py.

    Episode e resets with seed eval.reset_seed_base + e and the noise
    wrapper's generator is seeded from eval.reset_seed_base too, so every
    run at a noise level sees the same evaluation episodes and the same
    noise streams -- that is what pairs the comparison. Checkpoints from
    both engines load (the fast engine saves the old format), with or
    without torch.compile's "_orig_mod." key prefix.

      python evaluate_final.py --eval.checkpoint=RUN_DIR/chunk_final.pt \
        --chunk.chunk_len=5 --noise.execution_sigma=0.1 \
        --eval.execution=every_step --general.env_name=...
"""

import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import json
import pathlib
import sys

import torch

from sac_chunked.evaluation_chunk import eval_chunk_in_env
from sac_chunked.experiment import OBS_KEY, build_env, load_config
from sac_chunked.sac_chunk_agent import ChunkAgent
from wm.chunk_selector import ChunkSelector


def main(argv=None):
    folder = pathlib.Path(__file__).resolve().parent
    config = load_config(folder, argv)
    chunk = config.chunk
    checkpoint_path = config.eval.checkpoint
    if not checkpoint_path:
        raise ValueError('evaluate_final.py needs --eval.checkpoint')

    # The evaluator never trains, so the dataset is not loaded.
    general = config.general.update({'seed_from_offline': False})
    env, _ = build_env(general, config.noise, config.eval.reset_seed_base)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    policy = ChunkAgent(
        repr_dim=obs_dim, action_dim=action_dim, chunk_len=chunk.chunk_len,
        device=device, lr=chunk.lr, hidden_dim=chunk.hidden_dim,
        num_layers=chunk.num_layers,
        critic_target_tau=chunk.critic_target_tau,
        ensemble=chunk.ensemble, alpha=chunk.alpha,
        flow_steps=chunk.flow_steps, q_agg=chunk.q_agg,
        compile_nets=False)
    policy.load_state_dict_all(
        torch.load(checkpoint_path, map_location=device))
    selector = ChunkSelector(None, policy, action_dim, chunk.chunk_len,
                             chunk.select_n, chunk.gamma, device)

    episodes = int(config.eval.final_episodes)
    reset_seeds = [int(config.eval.reset_seed_base) + e
                   for e in range(episodes)]
    results = eval_chunk_in_env(
        env, policy, episodes, OBS_KEY, chunk.chunk_len,
        eef_slice=tuple(chunk.eef_slice), record_video=False,
        selector=selector, execution=config.eval.execution,
        reset_seeds=reset_seeds)
    env.close()

    out_path = config.eval.out_path or str(
        pathlib.Path(checkpoint_path).parent
        / f'final_eval_{config.eval.execution}.json')
    payload = {
        'checkpoint': str(checkpoint_path),
        'env_name': config.general.env_name,
        'execution': config.eval.execution,
        'execution_sigma': float(config.noise.execution_sigma),
        'chunk_len': int(chunk.chunk_len),
        'seed': int(config.seed),
        'episodes': episodes,
        'reset_seed_base': int(config.eval.reset_seed_base),
        'success_rate': results['success_rate'],
        'mean_return': results['mean_return'],
        'episode_successes': results['episode_successes'],
        'episode_returns': results['episode_returns'],
    }
    with open(out_path, 'w') as handle:
        json.dump(payload, handle, indent=2)
    print(f'{config.eval.execution}: success {results["success_rate"]:.3f} '
          f'return {results["mean_return"]:.1f} over {episodes} episodes')
    print(f'Saved: {out_path}')


if __name__ == '__main__':
    main(sys.argv[1:])

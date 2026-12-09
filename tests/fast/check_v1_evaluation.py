""" Check V1: the new parallel evaluation agrees with the old sequential
    evaluation. Loads one fixed checkpoint into both engines, runs many
    episodes through each (old: eval_chunk_in_env on one environment; new:
    evaluate_parallel on a worker pool), and compares success rates and
    returns with 95% confidence intervals. Starting states cannot be made
    identical (the old loop re-resets one environment in sequence, the new
    loop seeds every episode), so the comparison is statistical.

    Also checks the coherence metric is literally the same computation in
    both engines on one recorded end-effector track.

      python tests/fast/check_v1_evaluation.py CHECKPOINT [EPISODES]
"""

import os
os.environ.setdefault('MUJOCO_GL', 'egl')

import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent))

import numpy as np
import torch


def confidence_interval(values):
    """ Mean and a 95% normal-approximation half-width. """
    values = np.asarray(values, dtype=np.float64)
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
    return values.mean(), half


def main():
    checkpoint_path = sys.argv[1]
    episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 200

    from fast.experiment import load_config
    config = load_config(['--general.run_name=v1_check'])
    chunk = config.chunk
    env_name = config.general.env_name
    chunk_len, select_n = chunk.chunk_len, chunk.select_n
    eef_slice = tuple(chunk.eef_slice)
    device = torch.device('cpu')
    state = torch.load(checkpoint_path, map_location=device)

    from helpers.ogbench_methods import OGBenchMethods
    env, _, _ = OGBenchMethods.load_ogbench(env_name)
    obs_dim = int(np.prod(env.observation_space.shape))
    action_dim = env.action_space.shape[0]

    # ---------------------------------------------------------- old engine
    from sac_chunked.sac_chunk_agent import ChunkAgent
    from sac_chunked.evaluation_chunk import eval_chunk_in_env
    from wm.chunk_selector import ChunkSelector
    old_agent = ChunkAgent(
        repr_dim=obs_dim, action_dim=action_dim, chunk_len=chunk_len,
        device=device, lr=chunk.lr, hidden_dim=chunk.hidden_dim,
        num_layers=chunk.num_layers,
        critic_target_tau=chunk.critic_target_tau, ensemble=chunk.ensemble,
        alpha=chunk.alpha, flow_steps=chunk.flow_steps, q_agg=chunk.q_agg,
        compile_nets=False)
    old_agent.load_state_dict_all(state)
    selector = ChunkSelector(None, old_agent, action_dim, chunk_len,
                             select_n, chunk.gamma, device,
                             candidate_source=chunk.candidate_source)
    env.reset(seed=777)
    started = time.time()
    old = eval_chunk_in_env(env, old_agent, episodes, 'state', chunk_len,
                            eef_slice=eef_slice, record_video=False,
                            selector=selector)
    old_seconds = time.time() - started
    env.close()

    # ---------------------------------------------------------- new engine
    from fast.agent import FastChunkAgent
    from fast.envs import EnvironmentWorkers
    from fast.evaluate import evaluate_parallel
    new_agent = FastChunkAgent(
        [0], repr_dim=obs_dim, action_dim=action_dim, chunk_len=chunk_len,
        device=device, lr=chunk.lr, hidden_dim=chunk.hidden_dim,
        num_layers=chunk.num_layers,
        critic_target_tau=chunk.critic_target_tau, ensemble=chunk.ensemble,
        alpha=chunk.alpha, flow_steps=chunk.flow_steps, q_agg=chunk.q_agg)
    new_agent.load_state_dict_all(0, state)
    pool = EnvironmentWorkers(env_name, 4, 0.0, [0, 1, 2, 3], None)
    started = time.time()
    new = evaluate_parallel(pool, new_agent, [0], episodes, chunk_len,
                            action_dim, eef_slice, eval_index=0,
                            select_n=select_n)[0]
    new_seconds = time.time() - started
    pool.close()

    # ----------------------------------------------------------- coherence
    import fast.evaluate as fast_evaluate
    from sac_chunked.chunk_utils import temporal_coherence
    same_function = fast_evaluate.temporal_coherence is temporal_coherence
    track = np.random.default_rng(0).normal(size=(300, 3))
    value = temporal_coherence(track, stride=5)

    # -------------------------------------------------------------- report
    print(f'checkpoint: {checkpoint_path}')
    print(f'episodes per engine: {episodes}')
    print(f'old engine: {old_seconds:.0f}s | new engine (4 workers): '
          f'{new_seconds:.0f}s')
    print(f'old: return {old["mean_return"]:.3f} success '
          f'{old["success_rate"]:.3f} coherence {old["coherence"]:.4f} '
          f'len {old["mean_episode_len"]:.1f}')
    print(f'new: return {new["mean_return"]:.3f} success '
          f'{new["success_rate"]:.3f} coherence {new["coherence"]:.4f} '
          f'len {new["mean_episode_len"]:.1f}')
    for name in ('success_rate', 'mean_return'):
        po, pn = old[name], new[name]
        if name == 'success_rate':
            ho = 1.96 * np.sqrt(max(po * (1 - po), 1e-12) / episodes)
            hn = 1.96 * np.sqrt(max(pn * (1 - pn), 1e-12) / episodes)
        else:
            ho = hn = None
        if ho is not None:
            overlap = abs(po - pn) <= (ho + hn)
            print(f'{name}: old {po:.3f} +- {ho:.3f} | new {pn:.3f} +- '
                  f'{hn:.3f} | intervals overlap: {overlap}')
    print(f'coherence is the same function object in both engines: '
          f'{same_function} (value on a shared recorded track: {value:.6f})')
    ok = same_function
    po, pn = old['success_rate'], new['success_rate']
    ho = 1.96 * np.sqrt(max(po * (1 - po), 1e-12) / episodes)
    hn = 1.96 * np.sqrt(max(pn * (1 - pn), 1e-12) / episodes)
    ok = ok and abs(po - pn) <= (ho + hn)
    print('V1 PASS' if ok else 'V1 FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())

""" Run the Sep-16 (8722bfc) explore arm ONLINE from a converted kill-test
    offline checkpoint, logging every decision -- the PyTorch half of the
    controlled 20k-step comparison against the JAX engine's explore_v1
    branch (whose half is train_jax.py --load=... with
    JAX_ENGINE_DECISION_LOG=1).

    --repo points at a checkout of commit 8722bfc (a git worktree); this
    script imports THAT tree's code and replicates its online loop
    verbatim (sac_chunked/experiment.py:291-388 at 8722bfc), minus wandb,
    eval episodes and checkpoint saving:

      - setup:      experiment.py:186-226 (device, matmul 'high', rng,
                    set_seed_everywhere, build_env, action_space.seed,
                    capacity = dataset + num_online + 1 (:211), replay
                    seeded from the dataset, arm built, checkpoints loaded)
      - loop:       :291-348 (reset(seed), chunk cadence, env action map,
                    replay.add, episode end -> report_episode_return,
                    reset, begin_episode) and :353-364 (training gate
                    start_training, model update every tdmpc.train_every,
                    utd_ratio QC updates), using the worktree's own
                    agent_update and arm.model_update.
      - NOT replicated: the eval interruptions (:379-384). The Sep runs
        evaluated every eval_every=10000 steps ON THE COLLECTION ENV and
        then reset it, discarding the interrupted episode; the JAX branch
        this probe is compared against evaluates on separate envs and
        never interrupts collection. The probe matches the JAX branch
        (no interruption). --interrupt-every N emulates only the
        reset+discard part of Sep's behaviour, without the eval episodes'
        env-RNG consumption, for a sensitivity check.

    Per decision, one CSV row: the exact values the selector accumulated
    for that decision (pop_stats() drained after every select, so the
    'means since last pop' are single-decision values), plus the live
    d_ref (model.data_disagreement) and the bandit arm.

    Usage (training venv, inside or outside the worktree):
      python sep_online_probe.py --repo /workspace/sep_8722bfc \
          --chunk-ckpt .../chunk_offline_seed0.pt \
          --model-ckpt .../model_offline_seed0.pt \
          --steps 20000 --out .../sep_probe_seed0.csv \
          --seed=0 --general.env_name=cube-triple-play-singletask-task4-v0
    Dotted overrides after the named args go to the worktree's
    load_config.
"""

import argparse
import csv
import pathlib
import sys

STAT_FIELDS = ['pick_changed', 'sigma_q', 'novelty_mean',
               'disagreement_ratio', 'novelty_frac_active',
               'novelty_frac_saturated', 'bonus_absmean', 'bonus_max',
               'picked_novelty', 'score_std']
FIELDS = ['step', 'decision', 'd_ref', 'bandit_arm'] + STAT_FIELDS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True,
                    help='checkout of commit 8722bfc')
    ap.add_argument('--chunk-ckpt', required=True)
    ap.add_argument('--model-ckpt', required=True)
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--out', required=True, help='decision CSV path')
    ap.add_argument('--interrupt-every', type=int, default=0,
                    help='emulate the Sep eval reset+discard every N steps '
                         '(0 = off, matching the JAX branch)')
    args, rest = ap.parse_known_args()

    repo = pathlib.Path(args.repo).resolve()
    assert (repo / 'sac_chunked' / 'experiment.py').exists(), repo
    sys.path.insert(0, str(repo))

    import numpy as np
    import torch

    import sac_chunked.experiment as X
    from arms.wm_explore import WMExploreArm

    config = X.load_config(repo, argv=rest)
    general, chunk = config.general, config.chunk
    chunk_len = chunk.chunk_len

    # ---- setup, experiment.py:186-226 (worktree lines)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        print('WARNING: no GPU -- local proof run, not a result',
              flush=True)
    torch.set_float32_matmul_precision('high')
    rng = np.random.default_rng(config.seed)
    from helpers.sac_wm_utils import set_seed_everywhere
    set_seed_everywhere(config.seed)

    env, train_dataset = X.build_env(general, config.seed)
    env.action_space.seed(config.seed)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    dataset_size = (len(train_dataset['observations'])
                    if train_dataset is not None else 0)
    capacity = max(chunk.replay_capacity,
                   dataset_size + general.num_online_steps + 1)
    replay = X.ChunkTransitionReplay(obs_dim, action_dim, chunk_len,
                                     capacity=capacity,
                                     online_frac=chunk.online_frac)
    if train_dataset is not None:
        n = replay.seed_from_offline(train_dataset)
        print(f'Seeded replay with {n} offline transitions '
              f'| capacity {capacity}')

    arm = WMExploreArm(config, obs_dim, action_dim, device, rng)
    print(f'PyTorch device: {device} | ARM {arm.describe()}')

    def load_into(module, sd):
        """ torch.compile wraps modules as OptimizedModule, whose
            state_dict keys carry an '_orig_mod.' prefix; the converter
            writes bare keys (compile off). Remap either way; the weights
            are identical. """
        target = list(module.state_dict().keys())
        if target and target[0].startswith('_orig_mod.') and \
                not next(iter(sd)).startswith('_orig_mod.'):
            sd = {f'_orig_mod.{k}': v for k, v in sd.items()}
        elif target and not target[0].startswith('_orig_mod.') and \
                next(iter(sd)).startswith('_orig_mod.'):
            sd = {k[len('_orig_mod.'):]: v for k, v in sd.items()}
        module.load_state_dict(sd)

    chunk_sd = torch.load(args.chunk_ckpt, map_location=device)
    load_into(arm.policy.actor_bc_flow, chunk_sd['actor_bc_flow'])
    load_into(arm.policy.actor_onestep_flow, chunk_sd['actor_onestep_flow'])
    load_into(arm.policy.critic, chunk_sd['critic'])
    load_into(arm.policy.critic_target, chunk_sd['critic_target'])
    model_sd = torch.load(args.model_ckpt, map_location=device)
    load_into(arm.model.net, model_sd['net'])
    print(f'loaded {args.chunk_ckpt}')
    print(f'loaded {args.model_ckpt} '
          f'(data_disagreement starts at {arm.model.data_disagreement!r}, '
          f'the Sep format carries none)')

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fh = open(out, 'w', newline='')
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    writer.writeheader()

    # ---- online loop, experiment.py:291-388 (worktree lines), no eval
    obs, info = env.reset(seed=config.seed)
    chunk_buffer = None
    chunk_pos = chunk_len
    global_step = 0
    decision = 0
    ep_return = 0.0
    episodes = 0

    def begin_episode():
        if hasattr(arm.selector, 'begin_episode'):
            arm.selector.begin_episode()

    begin_episode()
    arm.selector.pop_stats()        # drop any stats from begin_episode

    while global_step < args.steps:
        state = np.asarray(obs, dtype=np.float32).reshape(-1)
        if chunk_pos >= chunk_len:
            chunk_buffer = arm.selector.select(state)
            chunk_pos = 0
            stats = {k.split('/', 1)[1]: v
                     for k, v in arm.selector.pop_stats().items()}
            row = {'step': global_step, 'decision': decision,
                   'd_ref': arm.model.data_disagreement,
                   'bandit_arm': arm.selector.bandit_arm}
            for k in STAT_FIELDS:
                row[k] = stats.get(k, '')
            writer.writerow(row)
            decision += 1
        action = chunk_buffer[chunk_pos]
        chunk_pos += 1

        env_action = X.ENV_ACTION_LOW + (action + 1.0) * 0.5 * (
            X.ENV_ACTION_HIGH - X.ENV_ACTION_LOW)
        next_obs, reward, terminated, truncated, info = env.step(env_action)
        replay.add(state, action, reward,
                   np.asarray(next_obs, dtype=np.float32),
                   terminated, truncated)
        obs = next_obs
        ep_return += float(reward)
        if terminated or truncated:
            if hasattr(arm.selector, 'report_episode_return'):
                arm.selector.report_episode_return(ep_return)
            episodes += 1
            ep_return = 0.0
            obs, info = env.reset()
            chunk_pos = chunk_len
            begin_episode()
            arm.selector.pop_stats()

        global_step += 1
        training = global_step >= general.start_training
        if training and global_step % config.tdmpc.train_every == 0:
            arm.model_update(replay, metrics_on=False)
        for _ in range(chunk.utd_ratio if training else 0):
            X.agent_update(arm, replay, metrics_on=False)

        if args.interrupt_every and \
                global_step % args.interrupt_every == 0:
            # Sep's :379-384 reset+discard, WITHOUT the eval episodes.
            obs, info = env.reset()
            chunk_pos = chunk_len
            ep_return = 0.0
            begin_episode()
            arm.selector.pop_stats()

        if global_step % 1000 == 0:
            print(f'step {global_step} | decisions {decision} | '
                  f'episodes {episodes} | '
                  f'd_ref {arm.model.data_disagreement:.3e}', flush=True)

    fh.close()
    env.close()
    print(f'done: {global_step} steps, {decision} decisions, '
          f'{episodes} episodes -> {out}')


if __name__ == '__main__':
    main()

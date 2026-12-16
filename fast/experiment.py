""" The fast engine's training loop: the old sac_chunked/experiment.py
    protocol, with all seeds trained in one process -- offline phase then
    online, start_training, utd 1, num_seed_steps, episode resets, and
    evaluation interrupting the training episode at every eval_every steps
    with the training environments reset afterwards (the old loop
    evaluates on the training environment and resets it; the fast engine
    evaluates on a separate worker pool and resets every training
    environment afterwards, which reproduces the old loop's effect on
    training: the episode in progress is discarded and a fresh default
    reset follows).

    Logging: per seed, with the old metric names. With wandb enabled, one
    wandb run per seed (reinit='create_new'); the run name rule is
    general.run_name + '_s{seed}' unless it already ends with that exact
    suffix. With wandb disabled, each seed writes metrics.jsonl in its own
    output folder, one JSON line per logged dictionary, like the old
    engine. Output folders: general.out_dir/s{seed}/ with the old files
    (eval_log.csv, checkpoints, metrics.jsonl).

    Known old-engine quirk reproduced on purpose (named in the report):
    when an eval interrupts a training episode the old loop resets
    ep_return but NOT the discounted-return accumulator, so the next
    finished episode's select/realized_disc_return mixes in rewards from
    before the interruption. The fast engine reproduces that behaviour so
    diagnostics stay comparable. """

import json
import pathlib
import time

import elements
import numpy as np
import ruamel.yaml as yaml
import torch

from helpers.interop import numeric_metrics
from helpers.ogbench_methods import OGBenchMethods
from helpers.sac_wm_utils import set_seed_everywhere
from sac_chunked.evaluation_chunk import EvalCSV
from sac_chunked.experiment import prefixed
from fast.envs import EnvironmentWorkers
from fast.evaluate import evaluate_parallel
from fast.replay import FastChunkReplay

OBS_KEY = 'state'
ENV_ACTION_LOW = -1.0
ENV_ACTION_HIGH = 1.0


def load_config(argv=None):
    """ The old configs.yaml defaults plus the engine block from
        fast/configs_engine.yaml, then the same dotted CLI overrides the
        old scripts take (--chunk.select_n=16, --engine.seeds=0,1,2). """
    repo = pathlib.Path(__file__).resolve().parent.parent
    configs = yaml.YAML(typ='safe').load((repo / 'configs.yaml').read_text())
    engine = yaml.YAML(typ='safe').load(
        (repo / 'fast' / 'configs_engine.yaml').read_text())
    merged = dict(configs['defaults'])
    merged['engine'] = engine['engine']
    parsed, other = elements.Flags(configs=['defaults']).parse_known(argv)
    config = elements.Config(merged)
    for name in parsed.configs:
        if name != 'defaults':
            config = config.update(configs[name])
    return elements.Flags(config).parse(other)


def parse_seeds(value):
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    return [int(part) for part in str(value).split(',') if part != '']


class SeedLogger:
    """ One logging sink per seed: a wandb run when wandb is on, else a
        metrics.jsonl file in the seed's output folder. """

    def __init__(self, general, seed_value, out_dir, config):
        self.use_wandb = general.wandb_mode != 'disabled'
        if self.use_wandb:
            import wandb
            base = general.run_name
            if base and not base.endswith(f'_s{seed_value}'):
                name = f'{base}_s{seed_value}'
            else:
                name = base or None
            self.run = wandb.init(project=general.wandb_project,
                                  mode=general.wandb_mode, name=name,
                                  config=dict(config.flat),
                                  reinit='create_new')
        else:
            self.path = out_dir / 'metrics.jsonl'

    def log(self, metrics, step):
        if self.use_wandb:
            self.run.log(metrics, step=step)
            return
        row = {'step': int(step)}
        for key, value in metrics.items():
            try:
                row[key] = float(value)
            except (TypeError, ValueError):
                continue
        with open(self.path, 'a') as handle:
            handle.write(json.dumps(row) + '\n')

    def upload_checkpoints(self, out_dir, tag):
        """ One artifact per seed run; every upload is a new version. """
        if not self.use_wandb:
            return
        import wandb
        artifact = wandb.Artifact(self.run.name + '-checkpoints',
                                  type='checkpoint')
        for path in sorted(out_dir.glob(f'*_{tag}.pt')):
            artifact.add_file(str(path))
        self.run.log_artifact(artifact)

    def finish(self):
        if self.use_wandb:
            self.run.finish()


def run(config, arm_cls):
    if float(config.wm_explore.wm_online_frac) != 0.0:
        raise NotImplementedError(
            'wm_explore.wm_online_frac is implemented only in the JAX '
            'engine (train_jax.py); this engine would silently ignore it')
    if str(config.wm_explore.novelty_mode) != 'ref_ratio':
        raise NotImplementedError(
            f"wm_explore.novelty_mode={config.wm_explore.novelty_mode!r}: "
            f"this engine implements only 'ref_ratio'; 'disagreement' "
            f"exists only in the JAX engine (train_jax.py)")
    if str(config.wm_explore.controller) not in ('bandit', 'gate'):
        raise NotImplementedError(
            f"wm_explore.controller={config.wm_explore.controller!r}: this "
            f"engine implements 'bandit' and 'gate'; 'always' exists only "
            f"in the JAX engine (train_jax.py)")
    general = config.general
    chunk = config.chunk
    engine = config.engine
    seeds = parse_seeds(engine.seeds)
    num_seeds = len(seeds)
    chunk_len = chunk.chunk_len
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        print('*' * 78)
        print('* WARNING: torch cannot see a GPU -- the fast engine will run, slowly, on CPU.')
        print('*' * 78, flush=True)
    torch.set_float32_matmul_precision('high')
    set_seed_everywhere(seeds[0])

    out_root = pathlib.Path(general.out_dir)
    seed_dirs = []
    for seed_value in seeds:
        seed_dir = out_root / f's{seed_value}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        seed_dirs.append(seed_dir)
    loggers = [SeedLogger(general, seed_value, seed_dir, config)
               for seed_value, seed_dir in zip(seeds, seed_dirs)]

    # Dataset once, shared by every seed; the loader's environment is only
    # needed for the reward relabeling and closes right after.
    env, train_dataset, _ = OGBenchMethods.load_ogbench(
        general.env_name, dataset_folder=general.dataset_path or None)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    env.close()
    del env

    dataset_size = len(train_dataset['observations']) if general.seed_from_offline else 0
    capacity = max(chunk.replay_capacity, dataset_size + 1)
    replay = FastChunkReplay(num_seeds, obs_dim, action_dim, chunk_len, device,
                             capacity=capacity, base_seed=seeds[0])
    if general.seed_from_offline:
        n = replay.seed_from_offline(train_dataset)
        print(f'Seeded replay with {n} offline transitions, shared by '
              f'{num_seeds} seed(s) | capacity {capacity}')
    del train_dataset

    arm = arm_cls(config, obs_dim, action_dim, device, seeds)
    arm.attach_replay(replay)
    step = arm.build_step(replay)
    print(f'PyTorch device: {device} | chunk_len={chunk_len} '
          f'alpha={chunk.alpha} | compile mode {step.active_mode!r}')
    print(f'ARM  {arm.describe()}')

    eval_csvs = [EvalCSV(seed_dir / 'eval_log.csv', arm=arm.name,
                         env_name=general.env_name, seed=seed_value,
                         chunk_len=chunk_len)
                 for seed_value, seed_dir in zip(seeds, seed_dirs)]
    eef_slice = tuple(chunk.eef_slice)
    start_time = time.time()
    eval_pool = None
    eval_count = 0

    # Each training environment's noise generator is seeded from its own
    # agent seed, so a seed's environment noise does not depend on which
    # seeds share the process.
    train_pool = EnvironmentWorkers(
        general.env_name, num_seeds, config.noise.execution_sigma,
        [seed_value + config.noise.seed_offset for seed_value in seeds],
        general.dataset_path or None)
    train_pool.seed_action_spaces(seeds)

    def pull_step_metrics(step_metrics):
        """ One GPU-to-CPU transfer for the whole step dictionary:
            {name: (seeds,)} -> per-seed {name: float}. """
        names = list(step_metrics.keys())
        stacked = torch.stack([step_metrics[name].float() for name in names])
        values = stacked.cpu().numpy()
        return [{name: float(values[row, s]) for row, name in enumerate(names)}
                for s in range(num_seeds)]

    def log_training(step_metrics, log_step, n_updates, phase, online=False):
        per_seed = pull_step_metrics(step_metrics) if step_metrics else \
            [{} for _ in range(num_seeds)]
        diversity = arm.agent.chunk_diversity(last_batch_obs[0]) \
            if last_batch_obs else None
        stats = replay.success_stats
        for s in range(num_seeds):
            metrics = prefixed(per_seed[s], 'sac')
            if diversity is not None:
                metrics['sac/chunk_diversity'] = float(diversity[s])
            metrics['diagnosis/gradient_updates'] = n_updates
            metrics['diagnosis/phase'] = phase
            metrics.update(arm.extra_log(s))
            if model_metrics_cache[0]:
                metrics.update(prefixed(
                    {k: float(v[s]) for k, v in model_metrics_cache[0].items()},
                    'wm'))
            if online:
                metrics['diagnosis/replay_transitions'] = int(replay.size[s])
                metrics['replay/success_frac_total'] = float(stats['total_frac'][s])
                metrics['replay/success_frac_online'] = float(stats['online_frac'][s])
                metrics['replay/success_episodes_online'] = int(stats['online_success'][s])
            loggers[s].log(numeric_metrics(metrics), log_step)

    def run_eval(log_step, n_updates):
        nonlocal eval_pool, eval_count
        if eval_pool is None:
            pool_size = min(int(engine.env_workers),
                            num_seeds * general.eval_episodes)
            # Evaluation workers get their own noise seeds, independent of
            # the agent seeds: evaluation episodes at a noise level then see
            # the same noise streams in every run, which pairs comparisons.
            eval_pool = EnvironmentWorkers(
                general.env_name, max(pool_size, 1),
                config.noise.execution_sigma,
                [config.noise.seed_offset + 1000003 + index
                 for index in range(max(pool_size, 1))],
                general.dataset_path or None)
        record_video = any(logger.use_wandb for logger in loggers)
        results = evaluate_parallel(
            eval_pool, arm.agent, seeds, general.eval_episodes, chunk_len,
            action_dim, eef_slice, eval_count, chunk.select_n,
            record_video=record_video)
        eval_count += 1
        for s, result in enumerate(results):
            print(f'seed {seeds[s]} step {log_step:7d} | '
                  f'return {result["mean_return"]:.2f} | '
                  f'success {result["success_rate"]:.2f} | '
                  f'coherence {result["coherence"]:.4f} | '
                  f'{time.time() - start_time:.0f}s')
            eval_csvs[s].append(log_step, n_updates, time.time() - start_time,
                                result)
            log_dict = {
                'eval/mean_return': result['mean_return'],
                'eval/success_rate': result['success_rate'],
                'eval/coherence': result['coherence'],
                'eval/mean_episode_len': result['mean_episode_len'],
            }
            report = arm.report(replay)
            if report:
                log_dict.update(numeric_metrics(
                    {k: float(v[s]) if hasattr(v, '__len__') else float(v)
                     for k, v in report.items()}))
            if result['video'] is not None and loggers[s].use_wandb:
                import wandb
                log_dict['eval/video'] = wandb.Video(result['video'], fps=20,
                                                     format='mp4')
            loggers[s].log(log_dict, log_step)

    # ---------------------------------------------------------- offline
    n_updates = 0
    offline_steps = general.num_offline_steps
    last_batch_obs = []
    model_metrics_cache = [{}]
    for i in range(1, offline_steps + 1):
        on = (i % general.log_every == 0)
        if i % config.tdmpc.train_every == 0:
            model_metrics = arm.model_update(replay, metrics_on=on)
            if model_metrics:
                model_metrics_cache[0] = model_metrics
        metrics = step()
        if metrics is not None:
            n_updates += 1
        if on and metrics is not None:
            last_batch_obs = [replay.sample_chunks(chunk.batch_size, arm.gamma)[0]]
            log_training(metrics, i, n_updates, phase=0)
        if i % general.eval_every == 0:
            run_eval(i, n_updates)
        if general.offline_save_every \
                and i % general.offline_save_every == 0:
            for s, seed_dir in enumerate(seed_dirs):
                arm.save(seed_dir, 'latest', s)
                if general.upload_checkpoints:
                    loggers[s].upload_checkpoints(seed_dir, 'latest')
    if offline_steps > 0:
        for s, seed_dir in enumerate(seed_dirs):
            arm.save(seed_dir, 'offline', s)
        print(f'Offline phase done: {n_updates} policy updates per seed')

    # ----------------------------------------------------------- online
    observations = train_pool.reset(seeds=seeds)        # reset(seed=seed)
    chunk_positions = np.full(num_seeds, chunk_len, dtype=np.int64)
    chunk_buffers = np.zeros((num_seeds, chunk_len, action_dim), dtype=np.float32)
    ep_return = np.zeros(num_seeds)
    ep_disc_return = np.zeros(num_seeds)
    ep_disc_pow = np.ones(num_seeds)
    global_step = 0
    print(f'Starting online phase ({arm.describe()})')

    def begin_episode(seed_index):
        if hasattr(arm.selector, 'begin_episode'):
            arm.selector.begin_episode(seed_index)

    for s in range(num_seeds):
        begin_episode(s)

    while global_step < general.num_online_steps:
        states = observations.astype(np.float32)

        if global_step < general.num_seed_steps and offline_steps == 0:
            actions = train_pool.sample_actions(range(num_seeds))
        else:
            deciding = [s for s in range(num_seeds)
                        if chunk_positions[s] >= chunk_len]
            if deciding:
                chosen = arm.selector.select(states[deciding], deciding)
                for position, s in enumerate(deciding):
                    chunk_buffers[s] = chosen[position]
                    chunk_positions[s] = 0
            actions = np.stack([chunk_buffers[s, chunk_positions[s]]
                                for s in range(num_seeds)])
            chunk_positions += 1

        env_actions = ENV_ACTION_LOW + (actions + 1.0) * 0.5 \
            * (ENV_ACTION_HIGH - ENV_ACTION_LOW)
        next_obs, rewards, terminated, truncated, _ = train_pool.step(
            range(num_seeds), env_actions)
        replay.add(states, actions, rewards, next_obs, terminated, truncated)
        if hasattr(arm.selector, 'observe_step'):
            arm.selector.observe_step(rewards, terminated | truncated)

        observations = next_obs
        ep_return += rewards
        ep_disc_return += ep_disc_pow * rewards
        ep_disc_pow *= arm.gamma
        done = terminated | truncated
        if done.any():
            done_indices = [int(s) for s in np.nonzero(done)[0]]
            for s in done_indices:
                if hasattr(arm.selector, 'report_episode_return'):
                    arm.selector.report_episode_return(s, float(ep_return[s]))
                if hasattr(arm.selector, 'report_episode_discounted'):
                    arm.selector.report_episode_discounted(s, float(ep_disc_return[s]))
                ep_return[s] = 0.0
                ep_disc_return[s] = 0.0
                ep_disc_pow[s] = 1.0
                chunk_positions[s] = chunk_len
            reset_obs = train_pool.reset(done_indices)
            for position, s in enumerate(done_indices):
                observations[s] = reset_obs[position]
                begin_episode(s)

        global_step += 1
        log_step = offline_steps + global_step
        on = (global_step % general.log_every == 0)

        training = global_step >= general.start_training
        if training and global_step % config.tdmpc.train_every == 0:
            model_metrics = arm.model_update(replay, metrics_on=on)
            if model_metrics:
                model_metrics_cache[0] = model_metrics
        metrics = None
        for _ in range(chunk.utd_ratio if training else 0):
            metrics = step()
            if metrics is not None:
                n_updates += 1
        if on and metrics is not None:
            last_batch_obs = [replay.sample_chunks(chunk.batch_size, arm.gamma)[0]]
            log_training(metrics, log_step, n_updates, phase=1, online=True)

        if global_step % general.eval_every == 0:
            run_eval(log_step, n_updates)
            reset_obs = train_pool.reset()
            observations = reset_obs
            chunk_positions[:] = chunk_len
            # The old loop resets ep_return here but NOT the discounted
            # accumulator -- reproduced for identical diagnostics.
            ep_return[:] = 0.0
            for s in range(num_seeds):
                begin_episode(s)

        if global_step % general.save_every == 0:
            for s, seed_dir in enumerate(seed_dirs):
                arm.save(seed_dir, 'latest', s)

    for s, seed_dir in enumerate(seed_dirs):
        arm.save(seed_dir, 'final', s)
        if general.upload_checkpoints:
            loggers[s].upload_checkpoints(seed_dir, 'final')
    train_pool.close()
    if eval_pool is not None:
        eval_pool.close()
    for logger in loggers:
        logger.finish()
    print('Finish training')


def main(arm_cls, argv=None):
    return run(load_config(argv), arm_cls)

""" The fast, controlled test to run BEFORE the long runs (the brief's
    Part 7). Phase 1 trains AQC plus the world model offline once, with
    train_aqc_wm.py's exact code paths. Phase 2 evaluates the SAME
    networks under several execution rules on paired episodes (episode e
    resets the environment with seed quick.eval_seed + e in every mode,
    and AQC's sampling generator is re-seeded from the episode index at
    each episode start in every mode), then prints five verdict lines:

      1. AQC implementation check: aqc - qc >= 15 points, paired interval
         above 0 (else the long runs should not start).
      2. Method helps: aqc_wm beats aqc AND aqc_random, both paired
         intervals above 0.
      3. Timing matters: aqc_wm vs aqc_random; if aqc_every_step matches
         aqc_wm, the world model is only saving compute.
      4. Model tail matters: aqc_wm vs aqc_wm_repeat_tail.
      5. Single critic suffices: qc_wm vs aqc (the paper's limitation 3).

      python quick_test_aqc_wm.py                      # train, then evaluate
      python quick_test_aqc_wm.py --quick.load_dir=DIR # evaluate a checkpoint
"""

import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import csv
import json
import math
import multiprocessing
import pathlib

import numpy as np
import torch

from arms.aqc_arm import resolve_domain_settings
from sac_chunked.aqc_agent import AQCAgent, AQCStepController
from sac_chunked.aqc_wm_execution import (
    ReconsideringCommitmentController,
    WorldModelMonitor,
)
from sac_chunked.experiment import load_config, run
from train_aqc import normalized_argv

DEFAULT_ENVIRONMENT = 'cube-double-play-singletask-task4-v0'

MODES = ('qc', 'aqc', 'aqc_wm', 'aqc_wm_planned', 'aqc_wm_surprise',
         'aqc_wm_repeat_tail', 'aqc_random', 'aqc_every_step', 'qc_wm')
MODES_NEEDING_THE_MODEL = ('aqc_wm', 'aqc_wm_planned', 'aqc_wm_surprise',
                           'aqc_wm_repeat_tail', 'aqc_random',
                           'aqc_every_step', 'qc_wm')


class RandomReconsideration(ReconsideringCommitmentController):
    """ The timing control: reconsider at random mid-chunk steps with a
        fixed probability (aqc_wm's measured rate), everything else
        identical to the method. """

    def __init__(self, *args, probability, random_generator, **kwargs):
        super().__init__(*args, **kwargs)
        self.probability = float(probability)
        self.random_generator = random_generator

    def observe(self, next_observation, reward, done):
        super().observe(next_observation, reward, done)
        if not done and self._chunk is not None \
                and self._position < self._commitment \
                and self.random_generator.random() < self.probability:
            self._reconsider_now = True


class EveryStepReconsideration(ReconsideringCommitmentController):
    """ The upper-bound control: reconsider at every mid-chunk step. """

    def observe(self, next_observation, reward, done):
        super().observe(next_observation, reward, done)
        if not done and self._chunk is not None \
                and self._position < self._commitment:
            self._reconsider_now = True


# ------------------------------------------------------------ checkpoint

def find_checkpoint(directory):
    """ (aqc_state_path, model_state_path_or_None, environment_name).
        Prefers final, then latest, then offline saves. The environment
        comes from quick_meta.json (this script's own phase 1) or the
        run's eval_log.csv. """
    directory = pathlib.Path(directory)
    aqc_path = model_path = None
    for tag in ('final', 'latest', 'offline'):
        candidate = directory / f'aqc_{tag}.pt'
        if candidate.exists():
            aqc_path = candidate
            model_candidate = directory / f'model_{tag}.pt'
            model_path = model_candidate if model_candidate.exists() else None
            break
    if aqc_path is None:
        raise FileNotFoundError(
            f'no aqc_final.pt / aqc_latest.pt / aqc_offline.pt under '
            f'{directory}')
    meta_path = directory / 'quick_meta.json'
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        return aqc_path, model_path, meta['env_name'], meta['offline_only']
    log_path = directory / 'eval_log.csv'
    if not log_path.exists():
        raise FileNotFoundError(
            f'{directory} has neither quick_meta.json nor eval_log.csv, '
            f'so the checkpoint\'s environment is unknown')
    with open(log_path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'{log_path} has no rows')
    environment_name = rows[0]['env']
    # offline-only means the run never entered the online phase; a
    # metrics.jsonl row with diagnosis/phase 1 settles it.
    offline_only = True
    metrics_path = directory / 'metrics.jsonl'
    if metrics_path.exists():
        with open(metrics_path) as metrics_file:
            for line in metrics_file:
                if json.loads(line).get('diagnosis/phase', 0) == 1:
                    offline_only = False
                    break
    return aqc_path, model_path, environment_name, offline_only


def build_agent_from_checkpoint(aqc_state, config, obs_dim, action_dim,
                                device):
    meta = aqc_state['aqc_meta']
    agent = AQCAgent(
        repr_dim=obs_dim, action_dim=action_dim, horizon=meta['horizon'],
        scales=list(meta['scales']), expectile=meta['expectile'],
        device=device, lr=config.chunk.lr, hidden_dim=config.chunk.hidden_dim,
        num_layers=config.chunk.num_layers,
        critic_target_tau=config.chunk.critic_target_tau,
        ensemble=config.chunk.ensemble, num_samples=config.aqc.num_samples,
        flow_steps=config.chunk.flow_steps, q_agg=config.chunk.q_agg,
        optimizer=config.aqc.optimizer, weight_decay=config.aqc.weight_decay,
        target_argmax=config.aqc.target_argmax,
        score_normalization=config.aqc.score_normalization,
        score_epsilon=config.aqc.score_epsilon, seed=config.seed)
    agent.gamma = config.chunk.gamma
    agent.load_state_dict_all(aqc_state)
    agent.train(False)
    return agent


# ------------------------------------------------------------- one mode

def evaluate_mode(mode, serialized):
    """ Runs one mode's episodes; a spawned worker process calls this and
        writes the result to a JSON file. `serialized` carries everything
        picklable it needs. """
    import ogbench
    config_argv = serialized['argv']
    folder = pathlib.Path(serialized['folder'])
    config = load_config(folder, config_argv)
    config = config.update(serialized['config_updates'])
    device = torch.device('cpu') if not torch.cuda.is_available() \
        else torch.device('cuda')
    environment_name = serialized['environment_name']
    env = ogbench.make_env_and_datasets(environment_name, env_only=True)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    aqc_state = torch.load(serialized['aqc_path'], map_location=device)
    agent = build_agent_from_checkpoint(aqc_state, config, obs_dim,
                                        action_dim, device)
    horizon = agent.horizon
    if mode in ('qc', 'qc_wm'):
        agent.scales = [horizon]   # QC's selection: the long critic only

    model = proposer = None
    if mode in MODES_NEEDING_THE_MODEL:
        from tdmpc.agent import TDMPC2Model
        from wm.chunk_proposer import ChunkProposer
        model_state = torch.load(serialized['model_path'],
                                 map_location=device)
        model = TDMPC2Model(obs_dim, action_dim, device, config.tdmpc,
                            config.chunk.gamma, chunk_len=horizon,
                            num_dyn=config.wm.num_dyn)
        model.load_state_dict_all(model_state)
        proposer = ChunkProposer(
            config.tdmpc.latent_dim, horizon * action_dim, device,
            hidden=config.wm.proposer_hidden, lr=config.wm.proposer_lr)
        if 'proposer' in model_state:
            proposer.load_state_dict(model_state['proposer'])

    def build_monitor(planned, surprise):
        monitor = WorldModelMonitor(
            model, horizon, planned_checkpoints=planned, surprise=surprise,
            calibration_percentile=config.wm.calibration_percentile,
            calibration_samples=config.wm.calibration_samples,
            numpy_generator=np.random.default_rng(0))
        calibration = (torch.load(serialized['model_path'],
                                  map_location='cpu').get('calibration')
                       if serialized['model_path'] else None)
        if calibration and calibration['surprise_threshold'] is not None:
            monitor.surprise_threshold = calibration['surprise_threshold']
            monitor.disagreement_thresholds = \
                calibration['disagreement_thresholds']
        return monitor

    tail_generator = torch.Generator(device=device)
    random_generator = np.random.default_rng(0)

    def build_controller():
        if mode in ('qc', 'aqc'):
            return AQCStepController(agent,
                                     generator=agent.evaluation_generator)
        planned = mode in ('aqc_wm', 'aqc_wm_repeat_tail', 'aqc_wm_planned',
                           'qc_wm')
        surprise = mode in ('aqc_wm', 'aqc_wm_repeat_tail',
                            'aqc_wm_surprise', 'qc_wm')
        tail = 'repeat' if mode == 'aqc_wm_repeat_tail' else 'proposer'
        if mode == 'aqc_random':
            return RandomReconsideration(
                agent, build_monitor(False, False), proposer, tail,
                tail_generator=tail_generator,
                generator=agent.evaluation_generator,
                probability=serialized['random_probability'],
                random_generator=random_generator)
        if mode == 'aqc_every_step':
            return EveryStepReconsideration(
                agent, build_monitor(False, False), proposer, tail,
                tail_generator=tail_generator,
                generator=agent.evaluation_generator)
        return ReconsideringCommitmentController(
            agent, build_monitor(planned, surprise), proposer, tail,
            tail_generator=tail_generator,
            generator=agent.evaluation_generator)

    episodes = int(serialized['episodes'])
    eval_seed = int(serialized['eval_seed'])
    successes, returns, lengths = [], [], []
    mid_chunk_steps = reconsiderations = 0
    controller = build_controller()
    for episode in range(episodes):
        # identical start states and sampling noise across every mode
        agent.evaluation_generator.manual_seed(episode)
        tail_generator.manual_seed(episode + 1000003)
        random_generator = np.random.default_rng(episode)
        if hasattr(controller, 'random_generator'):
            controller.random_generator = random_generator
        obs, info = env.reset(seed=eval_seed + episode)
        controller.begin_episode()
        done = False
        episode_return = 0.0
        episode_success = False
        while not done:
            state = np.asarray(obs, dtype=np.float32).reshape(-1)
            action = controller.action(state)
            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            controller.observe(np.asarray(obs, dtype=np.float32).reshape(-1),
                               float(reward), done)
            episode_return += float(reward)
            episode_success = episode_success \
                or bool(info.get('success', False))
        successes.append(bool(episode_success))
        returns.append(episode_return)
        lengths.extend(controller._realized_lengths)
        controller._realized_lengths = []
        if isinstance(controller, ReconsideringCommitmentController):
            mid_chunk_steps += controller._mid_chunk_steps
            reconsiderations += controller._reconsiderations
            controller._mid_chunk_steps = 0
            controller._reconsiderations = 0

    env.close()
    return {
        'mode': mode,
        'successes': successes,
        'returns': returns,
        'mean_commitment': float(np.mean(lengths)) if lengths else 0.0,
        'reconsider_rate': reconsiderations / mid_chunk_steps
        if mid_chunk_steps else 0.0,
    }


def mode_worker(mode, serialized, result_path):
    result = evaluate_mode(mode, serialized)
    pathlib.Path(result_path).write_text(json.dumps(result))


# ------------------------------------------------------------ statistics

def wilson_interval(successes, total, z=1.96):
    if total == 0:
        return 0.0, 0.0, 1.0
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total
                           + z * z / (4 * total * total)) / denominator
    return p, max(0.0, center - margin), min(1.0, center + margin)


def paired_bootstrap(a, b, resamples=10000, seed=0):
    """ 95% interval of mean(a_e - b_e) over episode resamples. """
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    differences = a - b
    n = len(differences)
    means = differences[rng.integers(0, n, size=(resamples, n))].mean(axis=1)
    return (float(differences.mean()), float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)))


def mcnemar_exact(a, b):
    """ Exact two-sided McNemar p-value on paired binary outcomes. """
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * 0.5 ** n
    return min(1.0, 2.0 * tail)


# ------------------------------------------------------------------ main

def main(argv=None):
    folder = pathlib.Path(__file__).resolve().parent
    argv = normalized_argv(argv)
    config = load_config(folder, argv)
    environment_given = any(a.startswith('--general.env_name')
                            for a in argv)

    load_dir = str(config.quick.load_dir)
    offline_only_checkpoint = True
    if load_dir:
        aqc_path, model_path, environment_name, offline_only_checkpoint = \
            find_checkpoint(load_dir)
        if environment_given \
                and config.general.env_name != environment_name:
            print(f'note: --general.env_name ignored; the checkpoint was '
                  f'trained on {environment_name}')
    else:
        environment_name = config.general.env_name if environment_given \
            else DEFAULT_ENVIRONMENT

    config = config.update({'general.env_name': environment_name})
    horizon, scales, expectile = resolve_domain_settings(config)
    config = config.update({'chunk.chunk_len': horizon,
                            'aqc.horizon': horizon,
                            'aqc.scales': scales,
                            'aqc.expectile': expectile})
    out_dir = pathlib.Path(config.general.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------- phase 1: train
    if not load_dir:
        from arms.aqc_wm_arm import AQCWorldModelArm
        train_dir = out_dir / 'offline_training'
        training_config = config.update({
            'general.num_offline_steps': int(config.quick.offline_steps),
            'general.num_online_steps': 0,
            'general.out_dir': str(train_dir),
            'aqc.final_eval_episodes': 2,
        })
        run(training_config, AQCWorldModelArm)
        (train_dir / 'quick_meta.json').write_text(json.dumps(
            {'env_name': environment_name, 'offline_only': True}))
        aqc_path, model_path, _, _ = find_checkpoint(train_dir)

    # ------------------------------------------- phase 2: paired modes
    config_updates = {'general.env_name': environment_name,
                      'chunk.chunk_len': horizon,
                      'aqc.horizon': horizon, 'aqc.scales': scales,
                      'aqc.expectile': expectile}
    serialized = {
        'argv': argv, 'folder': str(folder),
        'config_updates': config_updates,
        'environment_name': environment_name,
        'aqc_path': str(aqc_path),
        'model_path': str(model_path) if model_path else None,
        'episodes': int(config.quick.episodes),
        'eval_seed': int(config.quick.eval_seed),
        'random_probability': 0.0,
    }

    modes = list(MODES)
    if model_path is None:
        skipped = [m for m in modes if m in MODES_NEEDING_THE_MODEL]
        modes = [m for m in modes if m not in MODES_NEEDING_THE_MODEL]
        print(f'checkpoint has no world model (train_aqc.py run): '
              f'skipping {skipped}')

    context = multiprocessing.get_context('spawn')
    results = {}

    def launch(wave):
        processes = {}
        for mode in wave:
            result_path = out_dir / f'quick_mode_{mode}.json'
            process = context.Process(
                target=mode_worker, args=(mode, serialized, str(result_path)))
            process.start()
            processes[mode] = (process, result_path)
        for mode, (process, result_path) in processes.items():
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(f'mode {mode} worker failed '
                                   f'(exit {process.exitcode})')
            results[mode] = json.loads(result_path.read_text())

    # aqc_random needs aqc_wm's measured rate, so it runs after
    first_wave = [m for m in modes if m != 'aqc_random']
    launch(first_wave)
    if 'aqc_random' in modes:
        serialized['random_probability'] = \
            results['aqc_wm']['reconsider_rate']
        launch(['aqc_random'])

    # ------------------------------------------------- table and verdicts
    lines = []
    header = (f'{"mode":<20} {"success":>8} {"wilson 95%":>18} '
              f'{"return":>10} {"commit":>7} {"reconsider":>10}')
    lines.append(header)
    table = {}
    for mode in modes:
        r = results[mode]
        p, lo, hi = wilson_interval(sum(r['successes']),
                                    len(r['successes']))
        table[mode] = {
            'success_rate': p, 'wilson_low': lo, 'wilson_high': hi,
            'mean_return': float(np.mean(r['returns'])),
            'mean_commitment': r['mean_commitment'],
            'reconsider_rate': r['reconsider_rate'],
        }
        lines.append(f'{mode:<20} {p:>8.3f} [{lo:>7.3f}, {hi:>7.3f}] '
                     f'{np.mean(r["returns"]):>10.1f} '
                     f'{r["mean_commitment"]:>7.2f} '
                     f'{r["reconsider_rate"]:>10.4f}')

    comparisons = {}
    if 'aqc' in results:
        for mode in modes:
            if mode == 'aqc':
                continue
            mean, lo, hi = paired_bootstrap(results[mode]['successes'],
                                            results['aqc']['successes'])
            comparisons[mode] = {
                'difference': mean, 'low': lo, 'high': hi,
                'mcnemar_p': mcnemar_exact(results[mode]['successes'],
                                           results['aqc']['successes']),
            }
            lines.append(f'{mode} - aqc: {mean:+.3f} [{lo:+.3f}, {hi:+.3f}] '
                         f'McNemar p={comparisons[mode]["mcnemar_p"]:.4f}')

    def difference(x, y):
        return paired_bootstrap(results[x]['successes'],
                                results[y]['successes'])

    verdicts = []
    if load_dir and not offline_only_checkpoint:
        verdicts.append('1. AQC implementation check: skipped (the loaded '
                        'checkpoint is not offline-only).')
    elif 'qc' in results and 'aqc' in results:
        mean, lo, _ = difference('aqc', 'qc')
        if mean >= 0.15 and lo > 0:
            verdicts.append(f'1. AQC implementation check: PASS '
                            f'(aqc - qc = {mean:+.3f}, interval above 0).')
        else:
            verdicts.append(f'1. AQC implementation check: FAIL '
                            f'(aqc - qc = {mean:+.3f}, low {lo:+.3f}): the '
                            f'implementation may be wrong, and the long '
                            f'runs should not start.')
    if 'aqc_wm' in results and 'aqc_random' in results:
        m1, l1, _ = difference('aqc_wm', 'aqc')
        m2, l2, _ = difference('aqc_wm', 'aqc_random')
        helps = l1 > 0 and l2 > 0
        verdicts.append(f'2. Method helps: {"YES" if helps else "NO"} '
                        f'(aqc_wm - aqc = {m1:+.3f} low {l1:+.3f}; '
                        f'aqc_wm - aqc_random = {m2:+.3f} low {l2:+.3f}).')
        m3, l3, h3 = difference('aqc_wm', 'aqc_random')
        verdicts.append(f'3. Timing matters: aqc_wm - aqc_random = '
                        f'{m3:+.3f} [{l3:+.3f}, {h3:+.3f}].')
        if table['aqc_every_step']['success_rate'] \
                >= table['aqc_wm']['success_rate']:
            verdicts.append('   aqc_every_step >= aqc_wm: the world model '
                            'is only saving compute.')
    if 'aqc_wm' in results and 'aqc_wm_repeat_tail' in results:
        m4, l4, h4 = difference('aqc_wm', 'aqc_wm_repeat_tail')
        verdicts.append(f'4. Model tail matters: aqc_wm - '
                        f'aqc_wm_repeat_tail = {m4:+.3f} '
                        f'[{l4:+.3f}, {h4:+.3f}].')
    if 'qc_wm' in results and 'aqc' in results:
        m5, l5, h5 = difference('qc_wm', 'aqc')
        verdicts.append(f'5. Single critic suffices: qc_wm - aqc = '
                        f'{m5:+.3f} [{l5:+.3f}, {h5:+.3f}].')

    lines.extend([''] + verdicts)
    report = '\n'.join(lines)
    print(report)
    (out_dir / 'quick_results.json').write_text(json.dumps(
        {'table': table, 'comparisons': comparisons,
         'verdicts': verdicts, 'environment': environment_name,
         'episodes': int(config.quick.episodes)}, indent=2))
    (out_dir / 'quick_results.md').write_text(
        '# Quick test results\n\n```\n' + report + '\n```\n')

    if config.general.wandb_mode != 'disabled':
        import wandb
        wandb.init(project=config.general.wandb_project,
                   mode=config.general.wandb_mode,
                   name=(config.general.run_name or 'quick_test_aqc_wm'))
        wandb_table = wandb.Table(
            columns=['mode', 'success_rate', 'wilson_low', 'wilson_high',
                     'mean_return', 'mean_commitment', 'reconsider_rate'],
            data=[[m] + [table[m][c] for c in
                         ('success_rate', 'wilson_low', 'wilson_high',
                          'mean_return', 'mean_commitment',
                          'reconsider_rate')] for m in modes])
        wandb.log({'quick/results': wandb_table})
        wandb.finish()
    return table


if __name__ == '__main__':
    main()

""" Part 3 profile: one short explore-arm run with wall time split into
    env stepping, training updates, world-model updates, candidate
    scoring and evaluation. The split decides the fast-engine choice, so
    it must run on the pod; a sandbox run of this script is a code test
    only.

    Wrappers synchronize CUDA before and after each section, so the
    printed seconds are honest but the run is a little slower than an
    unprofiled one. Environment stepping and candidate scoring that
    happen INSIDE an evaluation are attributed to evaluation, not to the
    online columns.

      python profile_wm_explore.py \
        --general.env_name=cube-triple-play-singletask-task4-v0

    Defaults set here: 2000 offline + 2000 online steps, evaluation every
    2000 steps (20 episodes, the run default), start_training 0 so the
    online 2000 steps carry the steady-state cost (collect + update every
    step), wandb disabled. """

import os

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('WANDB_BASE_URL', 'https://api.wandb.ai')

import collections
import pathlib
import sys
import time

import torch

from arms.wm_explore import WMExploreArm
from sac_chunked import experiment
from sac_chunked.replay import ChunkTransitionReplay
from tdmpc.agent import TDMPC2Model
from wm.chunk_selector import ChunkSelector

SECONDS = collections.defaultdict(float)
CALLS = collections.defaultdict(int)
DURATIONS = collections.defaultdict(list)
INSIDE_EVALUATION = [False]
WARMUP_CALLS = 200  # excluded from the steady-state stats, per section


def timed(name, fn, evaluation_variant=None):
    def wrapper(*args, **kwargs):
        label = name
        if evaluation_variant is not None and INSIDE_EVALUATION[0]:
            label = evaluation_variant
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        SECONDS[label] += elapsed
        CALLS[label] += 1
        DURATIONS[label].append(elapsed)
        return out
    return wrapper


def main(argv=None):
    print('torch.cuda.is_available():', torch.cuda.is_available())
    if not torch.cuda.is_available() and not os.environ.get('PROFILE_ALLOW_CPU'):
        print('no GPU: a CPU profile is meaningless for the engine decision. '
              'Set PROFILE_ALLOW_CPU=1 to run anyway (local script test only).')
        return 1

    experiment.agent_update = timed('training_updates',
                                    experiment.agent_update)
    WMExploreArm.model_update = timed('world_model_updates',
                                      WMExploreArm.model_update)
    ChunkSelector.select = timed(
        'candidate_scoring', ChunkSelector.select,
        evaluation_variant='evaluation_scoring_inside')
    # The two pieces of a world-model update that are neither compiled nor
    # GPU maths: the novelty-reference EMA (uncompiled 5-step rollout ending
    # in .item(), a host sync every update) and replay window sampling
    # (numpy gathers + synchronous host-to-device copies). Timed nested, so
    # their cost is ALSO inside world_model_updates above them.
    TDMPC2Model.update_novelty_reference = timed(
        'wm_novelty_reference_inside', TDMPC2Model.update_novelty_reference)
    ChunkTransitionReplay.sample_model_windows = timed(
        'wm_replay_sampling_inside', ChunkTransitionReplay.sample_model_windows)

    original_evaluation = experiment.eval_chunk_in_env

    def evaluation_wrapper(*args, **kwargs):
        INSIDE_EVALUATION[0] = True
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            out = original_evaluation(*args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            SECONDS['evaluation'] += time.perf_counter() - start
            CALLS['evaluation'] += 1
            return out
        finally:
            INSIDE_EVALUATION[0] = False
    experiment.eval_chunk_in_env = evaluation_wrapper

    original_build_env = experiment.build_env

    def build_env_with_timing(general, noise, seed):
        env, dataset = original_build_env(general, noise, seed)
        env.step = timed('env_stepping', env.step,
                         evaluation_variant='evaluation_env_inside')
        return env, dataset
    experiment.build_env = build_env_with_timing

    folder = pathlib.Path(__file__).resolve().parent
    overrides = ['--general.num_offline_steps=2000',
                 '--general.num_online_steps=2000',
                 '--general.start_training=0',
                 '--general.eval_every=2000',
                 '--general.wandb_mode=disabled',
                 '--general.out_dir=/workspace/explore_profile']
    config = experiment.load_config(folder, overrides + list(argv or []))
    wall_start = time.perf_counter()
    experiment.run(config, WMExploreArm)
    wall = time.perf_counter() - wall_start

    print(f'\nprofile over {config.general.num_offline_steps} offline '
          f'+ {config.general.num_online_steps} online steps '
          f'(start_training {config.general.start_training}):')
    accounted = 0.0
    inside_notes = {
        'evaluation_env_inside': ' (already inside evaluation above)',
        'evaluation_scoring_inside': ' (already inside evaluation above)',
        'wm_novelty_reference_inside':
            ' (already inside world_model_updates above)',
        'wm_replay_sampling_inside':
            ' (nearly all inside world_model_updates above; a few calls '
            'come from periodic diagnostics)',
    }
    for label in ('env_stepping', 'training_updates', 'world_model_updates',
                  'candidate_scoring', 'evaluation',
                  'evaluation_env_inside', 'evaluation_scoring_inside',
                  'wm_novelty_reference_inside', 'wm_replay_sampling_inside'):
        seconds = SECONDS[label]
        note = inside_notes.get(label, '')
        if not note:
            accounted += seconds
        print(f'  {label:<28} {seconds:9.1f} s over {CALLS[label]:6d} '
              f'calls{note}')
    print(f'  {"other (loop, logging)":<28} {wall - accounted:9.1f} s')
    print(f'  {"wall total":<28} {wall:9.1f} s')
    online = (SECONDS['env_stepping'] + SECONDS['training_updates']
              + SECONDS['world_model_updates'] + SECONDS['candidate_scoring'])
    # training_updates and world_model_updates also ran in the 2000
    # offline steps; the per-10k figure below charges each category at
    # its own per-call cost times the ONLINE loop's call pattern: one
    # env step, one selection per 5 steps, one agent update, and one
    # model update per tdmpc.train_every steps, per online step.
    mean_per_call = {label: SECONDS[label] / max(CALLS[label], 1)
                     for label in SECONDS}
    train_every = int(config.tdmpc.train_every)
    print(f'\nsteady state per call (first {WARMUP_CALLS} calls per section '
          f'excluded; compile/warmup lives there):')
    steady_per_call = {}
    for label in ('env_stepping', 'training_updates', 'world_model_updates',
                  'candidate_scoring', 'wm_novelty_reference_inside',
                  'wm_replay_sampling_inside'):
        steady = DURATIONS[label][WARMUP_CALLS:]
        if not steady:
            print(f'  {label:<28} only {len(DURATIONS[label])} calls, '
                  f'no steady-state sample')
            continue
        steady.sort()
        median = steady[len(steady) // 2]
        p90 = steady[int(len(steady) * 0.9)]
        steady_per_call[label] = median
        print(f'  {label:<28} median {median * 1000:8.2f} ms | '
              f'p90 {p90 * 1000:8.2f} ms over {len(steady):6d} calls')

    def cost(label):
        return steady_per_call.get(label, mean_per_call.get(label, 0.0))
    per_10k = 10000 * (cost('env_stepping')
                       + cost('candidate_scoring') / 5
                       + cost('training_updates')
                       + cost('world_model_updates') / train_every)
    print(f'\nonline sections, raw sum: {online:.1f} s')
    print(f'estimated seconds per 10k ONLINE steps (steady-state median '
          f'per call x the online call pattern, evaluation excluded; '
          f'mean per call where a section has no steady-state sample): '
          f'{per_10k:.1f}')
    print(f'evaluation: {SECONDS["evaluation"]:.1f} s over '
          f'{CALLS["evaluation"]} evaluation(s) of '
          f'{config.general.eval_episodes} episodes')


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))

""" Recollect an OGBench cube dataset with execution noise on the motors.

    The generation loop is OGBench's data_gen_scripts/generate_manipspace.py
    (github.com/seohongpark/ogbench, cube branch), with exactly three
    changes:
      1. The environment is wrapped in ExecutionNoiseWrapper, so every
         executed action carries Gaussian noise while the RECORDED action
         stays the commanded one (the script already records the action it
         passes to env.step, and qpos/qvel from info['prev_qpos'/'prev_qvel'],
         so nothing else changes).
      2. Explicit seeding. The official script defines --seed but never uses
         it; here numpy's global generator, the action space and the first
         reset are seeded from --seed so a collection is reproducible.
      3. The scripted policy's completion rate is measured: every time the
         oracle finishes a plan, the environment's own success signal
         (info['success']: the target cube within 4 cm of its target) says
         whether that attempted pick-and-place actually succeeded. The rate
         is printed and saved next to the dataset.

    Everything else -- episode counts, episode length, the expert noise on
    the plan oracle, the train/validation split -- matches the official
    cube-double-play command in data_gen_scripts/commands.sh:

      python collect_noisy_data.py --env_name=cube-double-v0 \
        --save_path=DIR/cube-double-play-v0.npz --num_episodes=1000 \
        --max_episode_steps=1001 --dataset_type=play --execution_sigma=0.1
"""

import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import json
import pathlib
from collections import defaultdict

import gymnasium
import numpy as np
import ogbench.manipspace  # noqa
from absl import app, flags
from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle
from ogbench.manipspace.oracles.plan.cube_plan import CubePlanOracle

from helpers.execution_noise import ExecutionNoiseWrapper

FLAGS = flags.FLAGS

flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'cube-double-v0', 'Environment name.')
flags.DEFINE_string('dataset_type', 'play', 'Dataset type.')
flags.DEFINE_string('save_path', None, 'Save path.')
flags.DEFINE_float('noise', 0.1, 'Action noise level.')
flags.DEFINE_float('noise_smoothing', 0.5, 'Action noise smoothing level for PlanOracle.')
flags.DEFINE_float('min_norm', 0.4, 'Minimum action norm for MarkovOracle.')
flags.DEFINE_float('p_random_action', 0, 'Probability of selecting a random action.')
flags.DEFINE_integer('num_episodes', 1000, 'Number of episodes.')
flags.DEFINE_integer('max_episode_steps', 1001, 'Number of episodes.')
flags.DEFINE_float('execution_sigma', 0.0,
                   'Standard deviation of the Gaussian noise added to every '
                   'EXECUTED action (the recorded action stays commanded).')
flags.DEFINE_integer('execution_noise_seed_offset', 20261,
                     'Added to --seed to seed the execution noise generator.')


def main(_):
    assert FLAGS.dataset_type in ['play', 'noisy']
    assert 'cube' in FLAGS.env_name
    # 'play': Use a non-Markovian oracle (PlanOracle) that follows a pre-computed plan.
    # 'noisy': Use a Markovian, closed-loop oracle (MarkovOracle) with Gaussian action noise.

    # Initialize environment.
    env = gymnasium.make(
        FLAGS.env_name,
        terminate_at_goal=False,
        mode='data_collection',
        max_episode_steps=FLAGS.max_episode_steps,
    )
    env = ExecutionNoiseWrapper(
        env, FLAGS.execution_sigma,
        FLAGS.seed + FLAGS.execution_noise_seed_offset)

    # Initialize oracles.
    oracle_type = 'plan' if FLAGS.dataset_type == 'play' else 'markov'
    if oracle_type == 'markov':
        agents = {
            'cube': CubeMarkovOracle(env=env, min_norm=FLAGS.min_norm),
        }
    else:
        agents = {
            'cube': CubePlanOracle(env=env, noise=FLAGS.noise, noise_smoothing=FLAGS.noise_smoothing),
        }

    np.random.seed(FLAGS.seed)
    env.action_space.seed(FLAGS.seed)

    # Collect data.
    dataset = defaultdict(list)
    total_steps = 0
    total_train_steps = 0
    attempted_tasks = 0
    completed_tasks = 0
    num_train_episodes = FLAGS.num_episodes
    num_val_episodes = FLAGS.num_episodes // 10
    for ep_idx in range(num_train_episodes + num_val_episodes):
        if ep_idx == 0:
            ob, info = env.reset(seed=FLAGS.seed)
        else:
            ob, info = env.reset()

        # Set the cube stacking probability for this episode.
        if 'single' in FLAGS.env_name:
            p_stack = 0.0
        elif 'double' in FLAGS.env_name:
            p_stack = np.random.uniform(0.0, 0.25)
        elif 'triple' in FLAGS.env_name:
            p_stack = np.random.uniform(0.05, 0.35)
        elif 'quadruple' in FLAGS.env_name:
            p_stack = np.random.uniform(0.1, 0.5)
        elif 'octuple' in FLAGS.env_name:
            p_stack = np.random.uniform(0.0, 0.35)
        else:
            p_stack = 0.5

        if oracle_type == 'markov':
            # Set the action noise level for this episode.
            xi = np.random.uniform(0, FLAGS.noise)

        agent = agents[info['privileged/target_task']]
        agent.reset(ob, info)

        done = False
        step = 0

        while not done:
            if np.random.rand() < FLAGS.p_random_action:
                # Sample a random action.
                action = env.action_space.sample()
            else:
                # Get an action from the oracle.
                action = agent.select_action(ob, info)
                action = np.array(action)
                if oracle_type == 'markov':
                    # Add Gaussian noise to the action.
                    action = action + np.random.normal(0, [xi, xi, xi, xi * 3, xi * 10], action.shape)
            action = np.clip(action, -1, 1)
            next_ob, _reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if agent.done:
                # The oracle finished its plan: the environment's success
                # signal says whether the attempted pick-and-place put the
                # target cube at its target.
                attempted_tasks += 1
                completed_tasks += int(bool(info['success']))
                # Set a new task when the current task is done.
                agent_ob, agent_info = env.unwrapped.set_new_target(p_stack=p_stack)
                agent = agents[agent_info['privileged/target_task']]
                agent.reset(agent_ob, agent_info)

            dataset['observations'].append(ob)
            dataset['actions'].append(action)
            dataset['terminals'].append(done)
            dataset['qpos'].append(info['prev_qpos'])
            dataset['qvel'].append(info['prev_qvel'])

            ob = next_ob
            step += 1

        total_steps += step
        if ep_idx < num_train_episodes:
            total_train_steps += step
        if (ep_idx + 1) % 10 == 0:
            print(f'episode {ep_idx + 1}/{num_train_episodes + num_val_episodes} '
                  f'| steps {total_steps} | completion '
                  f'{completed_tasks}/{attempted_tasks}', flush=True)

    print('Total steps:', total_steps)
    completion_rate = completed_tasks / max(attempted_tasks, 1)
    print(f'Scripted policy completion rate: {completion_rate:.4f} '
          f'({completed_tasks}/{attempted_tasks})')

    train_path = FLAGS.save_path
    val_path = FLAGS.save_path.replace('.npz', '-val.npz')
    pathlib.Path(train_path).parent.mkdir(parents=True, exist_ok=True)

    # Split the dataset into training and validation sets.
    train_dataset = {}
    val_dataset = {}
    for k, v in dataset.items():
        if 'observations' in k and v[0].dtype == np.uint8:
            dtype = np.uint8
        elif k == 'terminals':
            dtype = bool
        else:
            dtype = np.float32
        train_dataset[k] = np.array(v[:total_train_steps], dtype=dtype)
        val_dataset[k] = np.array(v[total_train_steps:], dtype=dtype)

    for path, dataset in [(train_path, train_dataset), (val_path, val_dataset)]:
        np.savez_compressed(path, **dataset)

    summary_path = train_path.replace('.npz', '-collection.json')
    with open(summary_path, 'w') as handle:
        json.dump({
            'execution_sigma': FLAGS.execution_sigma,
            'seed': FLAGS.seed,
            'num_episodes': FLAGS.num_episodes,
            'total_steps': total_steps,
            'total_train_steps': total_train_steps,
            'attempted_tasks': attempted_tasks,
            'completed_tasks': completed_tasks,
            'completion_rate': completion_rate,
        }, handle, indent=2)
    print(f'Saved: {train_path}, {val_path}, {summary_path}')


if __name__ == '__main__':
    app.run(main)

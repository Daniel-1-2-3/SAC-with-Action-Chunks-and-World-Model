""" The one training loop every arm runs.

    Offline phase: gradient updates on the static dataset, no interaction.
    Online phase: act in chunks, store transitions, update. Evaluate every
    eval_every steps. This is QC's main.py protocol, and every number in the
    QC paper's tables uses it.

    An arm plugs into this loop through the `Arm` interface below. The loop
    itself is arm-agnostic: it does not know whether a latent model exists.
    That is what keeps the comparison controlled -- the only code that
    differs between two arms is inside their Arm classes. """

import json
import pathlib
import time

import elements
import numpy as np
import ruamel.yaml as yaml
import torch

from sac_chunked.sac_chunk_agent import ChunkAgent
from sac_chunked.replay import ChunkTransitionReplay
from sac_chunked.evaluation_chunk import eval_chunk_in_env, EvalCSV
from helpers.sac_wm_utils import set_seed_everywhere
from helpers.interop import numeric_metrics

OBS_KEY = 'state'
ENV_ACTION_LOW = -1.0
ENV_ACTION_HIGH = 1.0


# ------------------------------------------------------------------ config

def load_config(folder, argv=None):
    """ configs.yaml `defaults`, plus any presets named with --configs (none
        are defined today), plus dotted CLI overrides (--chunk.select_n=16). """
    configs_txt = elements.Path(pathlib.Path(folder) / 'configs.yaml').read()
    configs = yaml.YAML(typ='safe').load(configs_txt)
    parsed, other = elements.Flags(configs=['defaults']).parse_known(argv)
    config = elements.Config(configs['defaults'])
    for name in parsed.configs:
        if name != 'defaults':
            config = config.update(configs[name])
    return elements.Flags(config).parse(other)


def prefixed(d, default_prefix):
    return {k if '/' in k else f'{default_prefix}/{k}': v for k, v in d.items()}


# --------------------------------------------------------------------- env

def build_env(general, seed):
    """ (env, offline_dataset), OGBench. """
    from helpers.ogbench_methods import OGBenchMethods
    import ogbench
    if general.seed_from_offline:
        env, train_dataset, _ = OGBenchMethods.load_ogbench(general.env_name)
        return env, train_dataset
    return ogbench.make_env_and_datasets(general.env_name, env_only=True), None


# --------------------------------------------------------------------- arm

class Arm:
    """ What an arm must provide. The base class IS the combined arm: QC-FQL with
        the critic picking the best of select_n candidate chunks, no model
        anywhere.

        Subclasses override exactly the hook their idea changes:
          build_policy     the agent (ChunkAgent = QC-FQL)
          build_selector   what picks the candidate chunk at act time
          critic_target    what the QC critic regresses onto
          model_update     how the latent model (if any) trains
          report           model diagnostics at eval, zero env steps """

    name = 'combined'

    def __init__(self, config, obs_dim, action_dim, device, rng):
        self.config = config
        self.chunk = config.chunk
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device
        self.rng = rng
        self.gamma = self.chunk.gamma
        self.chunk_len = self.chunk.chunk_len
        self.gamma_h = self.gamma ** self.chunk_len
        self.model = None
        self.policy = self.build_policy()
        self.build_model()
        self.selector = self.build_selector()

    def build_policy(self):
        """ QC-FQL (acfql.py, actor_type=distill-ddpg). """
        return ChunkAgent(
            repr_dim=self.obs_dim, action_dim=self.action_dim, chunk_len=self.chunk_len,
            device=self.device, lr=self.chunk.lr, hidden_dim=self.chunk.hidden_dim,
            num_layers=self.chunk.num_layers,
            critic_target_tau=self.chunk.critic_target_tau,
            ensemble=self.chunk.ensemble, alpha=self.chunk.alpha,
            flow_steps=self.chunk.flow_steps, q_agg=self.chunk.q_agg,
            compile_nets=self.chunk.compile_nets)

    def build_model(self):
        return None

    def build_selector(self):
        from wm.chunk_selector import ChunkSelector
        return ChunkSelector(None, self.policy, self.action_dim, self.chunk_len,
                             self.chunk.select_n, self.gamma, self.device)

    def describe(self):
        n = self.chunk.select_n
        return (f'{self.name}: critic best-of-{n}' if n > 1
                else f'{self.name}: plain QC-FQL (select_n=1)')

    def critic_target(self, next_obs, reward, mask, metrics_on=False):
        """ QC eq. 15: R_real + gamma^h * mask * Q_target(s', mu(s', z)).
            metrics_on lets an override skip its own bookkeeping syncs on
            steps whose metrics are discarded. """
        with torch.no_grad():
            return reward + self.gamma_h * mask * self.policy.chunk_target_values(next_obs)

    def model_update(self, replay, metrics_on):
        return {}

    def report(self, replay):
        return {}

    def log_extra(self):
        out = self.selector.pop_stats()
        if self.model is not None:
            out['diagnosis/wm_param_norm'] = self.model.param_norm()
        return out

    def save(self, out_dir, tag):
        torch.save(self.policy.state_dict_all(), out_dir / f'chunk_{tag}.pt')
        if self.model is not None:
            torch.save(self.model.state_dict_all(), out_dir / f'model_{tag}.pt')


# ------------------------------------------------------------ QC-FQL update

def agent_update(arm, replay, metrics_on=True):
    """ One QC-FQL critic + actor update on real replay chunks. Identical in
        every arm except for what critic_target returns. """
    if hasattr(arm, 'agent_update'):
        # An arm with its own update (AQC: multi-scale losses on h-step
        # windows, its own generators). The combined arm has no such hook
        # and takes the path below untouched.
        return arm.agent_update(replay, metrics_on)
    chunk = arm.chunk
    batch = replay.sample_chunks(chunk.batch_size, arm.device, arm.rng, arm.gamma)
    if batch is None:
        return None
    b_obs, b_chunk, b_rew, b_mask, b_valid, b_step_valid, b_next = batch

    targets = arm.critic_target(b_next, b_rew, b_mask, metrics_on=metrics_on)

    # acfql total_loss + _update: one batch, critic and actor losses from the
    # same pre-update parameters, one combined backward, then the polyak
    # target update -- see ChunkAgent.update.
    metrics = {}
    metrics.update(prefixed(arm.policy.update(
        b_obs, b_chunk, targets, b_valid, bc_feat=b_obs, bc_chunk=b_chunk,
        bc_valid=b_step_valid, metrics_on=metrics_on), 'sac'))
    arm.policy.update_target()

    if not metrics_on:
        return metrics
    metrics['sac/mean_chunk_reward'] = b_rew.mean().item()
    metrics['sac/mean_chunk_mask'] = b_mask.mean().item()
    metrics['sac/valid_frac'] = b_valid.mean().item()
    metrics['sac/chunk_diversity'] = arm.policy.chunk_diversity(b_obs)
    metrics['diagnosis/batch_reward_max'] = b_rew.max().item()
    return metrics


# --------------------------------------------------------------------- run

def run(config, arm_cls):
    general = config.general
    chunk = config.chunk
    out_dir = pathlib.Path(general.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    chunk_len = chunk.chunk_len
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        print('*' * 78)
        print('* WARNING: torch cannot see a GPU -- this run will be ~50x slower on CPU.')
        print('* Check nvidia-smi, then reinstall torch from the CUDA index (bash install.sh).')
        print('*' * 78, flush=True)
    torch.set_float32_matmul_precision('high')
    rng = np.random.default_rng(config.seed)
    set_seed_everywhere(config.seed)

    use_wandb = general.wandb_mode != 'disabled'
    if use_wandb:
        import wandb
        wandb.init(project=general.wandb_project, mode=general.wandb_mode,
                   name=(general.run_name or None), config=config.flat)
        log = lambda d, step: wandb.log(d, step=step)
    else:
        # wandb disabled: the logged dictionaries still land somewhere
        # readable, one JSON line each, so a run can be checked offline.
        # Pure output -- no randomness, no computation, no effect on results.
        metrics_path = out_dir / 'metrics.jsonl'

        def log(d, step):
            row = {'step': int(step)}
            for k, v in d.items():
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    continue
            with open(metrics_path, 'a') as f:
                f.write(json.dumps(row) + '\n')

    env, train_dataset = build_env(general, config.seed)
    env.action_space.seed(config.seed)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    # main.py sizes the buffer as max(buffer_size, dataset.size + 1). When
    # the dataset is bigger than buffer_size minus the online steps (cube-
    # triple's 3M is), online transitions wrap the ring and overwrite the
    # OLDEST offline transitions, raising the online fraction of every
    # uniform batch late in training -- reproduced exactly.
    dataset_size = len(train_dataset['observations']) if train_dataset is not None else 0
    capacity = max(chunk.replay_capacity, dataset_size + 1)
    replay = ChunkTransitionReplay(obs_dim, action_dim, chunk_len, capacity=capacity,
                                   online_frac=chunk.online_frac)
    if train_dataset is not None:
        n = replay.seed_from_offline(train_dataset)
        print(f'Seeded replay with {n} offline transitions '
              f'({replay.offline_episodes} episodes, success frac '
              f'{replay.success_stats["offline_frac"]:.2f}) | capacity {capacity}')

    arm = arm_cls(config, obs_dim, action_dim, device, rng)
    if hasattr(arm, 'attach_replay'):
        arm.attach_replay(replay)
    print(f'PyTorch device: {device} | chunk_len={chunk_len} alpha={chunk.alpha}')
    print(f'ARM  {arm.describe()}')
    if general.model_ckpt and arm.model is not None:
        print(f'Loading latent model checkpoint: {general.model_ckpt}')
        arm.model.load_state_dict_all(torch.load(general.model_ckpt, map_location=device))

    eval_csv = EvalCSV(out_dir / 'eval_log.csv', arm=arm.name,
                       env_name=general.env_name, seed=config.seed, chunk_len=chunk_len)
    eef_slice = tuple(chunk.eef_slice)
    start_time = time.time()
    history = []
    last_extra = {}

    def run_eval(step, n_updates):
        # Controller arms (AQC) evaluate through a FRESH per-evaluation
        # controller on an evaluation-only generator re-seeded from
        # (seed, step), and reset each evaluation episode from
        # (seed, step, episode index), so evaluation consumes no training
        # randomness and two training files see identical start states.
        # Absent the hook (the combined arm), nothing changes.
        controller = arm.build_evaluation_controller(step) \
            if hasattr(arm, 'build_evaluation_controller') else None
        episode_seed_base = (config.seed * 1000003 + step) % (2 ** 31) \
            if controller is not None else None
        results = eval_chunk_in_env(
            env, arm.policy, general.eval_episodes, OBS_KEY, chunk_len,
            eef_slice=eef_slice, record_video=use_wandb, selector=arm.selector,
            controller=controller, episode_seed_base=episode_seed_base)
        print(f'step {step:7d} | return {results["mean_return"]:.2f} | '
              f'success {results["success_rate"]:.2f} | '
              f'coherence {results["coherence"]:.4f} | '
              f'{time.time() - start_time:.0f}s')
        eval_csv.append(step, n_updates, time.time() - start_time, results)
        history.append((step, results['mean_return'], results['success_rate']))
        log_dict = {
            'eval/mean_return': results['mean_return'],
            'eval/success_rate': results['success_rate'],
            'eval/coherence': results['coherence'],
            'eval/mean_episode_len': results['mean_episode_len'],
        }
        rep = arm.report(replay)
        if rep:
            log_dict.update(numeric_metrics(rep))
        if hasattr(arm, 'extra_evaluations'):
            # A second pass with a different execution rule on the same
            # networks (AQC+WM's eval_plain/). Same per-episode reset
            # seeds, so the passes see identical start states.
            for prefix, extra_controller in arm.extra_evaluations(step):
                extra = eval_chunk_in_env(
                    env, arm.policy, general.eval_episodes, OBS_KEY,
                    chunk_len, eef_slice=eef_slice, record_video=False,
                    selector=None, controller=extra_controller,
                    episode_seed_base=episode_seed_base)
                log_dict[f'{prefix}/success_rate'] = extra['success_rate']
                log_dict[f'{prefix}/mean_return'] = extra['mean_return']
                log_dict[f'{prefix}/coherence'] = extra['coherence']
        # Selection attribution since the last log step, so a run without
        # wandb still shows whether the model is doing anything.
        attrib = {k: v for k, v in last_extra.items()
                  if k.startswith('select/')}
        if attrib:
            print('  attribution: ' + '  '.join(
                f'{k.split("/", 1)[1]} {v:.3f}' for k, v in sorted(attrib.items())))
        if results['video'] is not None:
            import wandb
            log_dict['eval/video'] = wandb.Video(results['video'], fps=20, format='mp4')
        log(log_dict, step)

    # ---------------------------------------------------------- offline
    n_updates = 0
    offline_steps = general.num_offline_steps
    for i in range(1, offline_steps + 1):
        on = (i % general.log_every == 0)
        metrics = {}
        if i % config.tdmpc.train_every == 0:
            metrics.update(prefixed(arm.model_update(replay, metrics_on=on), 'wm'))
        m = agent_update(arm, replay, metrics_on=on)
        if m is not None:
            metrics.update(m)
            n_updates += 1
        if on:
            metrics['diagnosis/gradient_updates'] = n_updates
            metrics['diagnosis/phase'] = 0
            last_extra = arm.log_extra()
            metrics.update(last_extra)
            log(numeric_metrics(metrics), i)
        if i % general.eval_every == 0:
            run_eval(i, n_updates)
            env.reset()
    if offline_steps > 0:
        arm.save(out_dir, 'offline')
        print(f'Offline phase done: {n_updates} policy updates')

    # ----------------------------------------------------------- online
    obs, info = env.reset(seed=config.seed)
    chunk_buffer = None
    chunk_pos = chunk_len
    global_step = 0
    ep_return = 0.0
    ep_disc_return, ep_disc_pow = 0.0, 1.0
    print(f'Starting online phase ({arm.describe()})')

    def begin_episode():
        # Start of a REAL online episode: a model arm's per-episode
        # controller (bandit) picks its arm here. Absent elsewhere.
        if hasattr(arm.selector, 'begin_episode'):
            arm.selector.begin_episode()

    begin_episode()

    while global_step < general.num_online_steps:
        state = np.asarray(obs, dtype=np.float32).reshape(-1)

        if global_step < general.num_seed_steps and offline_steps == 0:
            action = env.action_space.sample()
        elif hasattr(arm, 'step_controller'):
            # Variable-length commitments (AQC): the controller decides
            # (k*, chunk) and serves one action per step; observe() below
            # advances it. The combined arm has no step_controller and
            # takes the fixed-chunk path untouched.
            action = arm.step_controller.action(state)
        else:
            # The chunk is executed fully before the next decision, matching
            # main.py's action_queue. The selector chooses WHICH chunk runs;
            # the open-loop commitment length is unchanged.
            if chunk_pos >= chunk_len:
                chunk_buffer = arm.selector.select(state)
                chunk_pos = 0
            action = chunk_buffer[chunk_pos]
            chunk_pos += 1

        env_action = ENV_ACTION_LOW + (action + 1.0) * 0.5 * (ENV_ACTION_HIGH - ENV_ACTION_LOW)
        next_obs, reward, terminated, truncated, info = env.step(env_action)
        next_state = np.asarray(next_obs, dtype=np.float32)
        replay.add(state, action, reward, next_state, terminated, truncated)
        if hasattr(arm, 'step_controller'):
            arm.step_controller.observe(next_state.reshape(-1), float(reward),
                                        bool(terminated or truncated))
        if hasattr(arm.selector, 'observe_step'):
            arm.selector.observe_step(float(reward), bool(terminated or truncated))

        obs = next_obs
        ep_return += float(reward)
        ep_disc_return += ep_disc_pow * float(reward)
        ep_disc_pow *= arm.gamma
        if terminated or truncated:
            # Real online episode finished: feed its return to the selector's
            # learning-progress gate (model arms; absent in this tree). Eval
            # episodes never come through here.
            if hasattr(arm.selector, 'report_episode_return'):
                arm.selector.report_episode_return(ep_return)
            # Realized DISCOUNTED return of the finished episode -- the
            # ground truth that value estimates promise. Consumed by
            # selectors that calibrate a value function against it.
            if hasattr(arm.selector, 'report_episode_discounted'):
                arm.selector.report_episode_discounted(ep_disc_return)
            ep_return = 0.0
            ep_disc_return, ep_disc_pow = 0.0, 1.0
            obs, info = env.reset()
            chunk_pos = chunk_len
            begin_episode()

        global_step += 1
        log_step = offline_steps + global_step
        on = (global_step % general.log_every == 0)
        metrics = {}

        training = global_step >= general.start_training
        # main.py: `if i >= FLAGS.start_training`. No gradient updates for
        # the first start_training online steps -- just interaction, so the
        # buffer accumulates fresh online transitions before training resumes
        # on them.
        if training and global_step % config.tdmpc.train_every == 0:
            metrics.update(prefixed(arm.model_update(replay, metrics_on=on), 'wm'))
        for _ in range(chunk.utd_ratio if training else 0):
            m = agent_update(arm, replay, metrics_on=on)
            if m is not None:
                metrics.update(m)
                n_updates += 1

        if on:
            metrics['diagnosis/replay_transitions'] = len(replay)
            metrics['diagnosis/gradient_updates'] = n_updates
            metrics['diagnosis/phase'] = 1
            last_extra = arm.log_extra()
            metrics.update(last_extra)
            s = replay.success_stats
            metrics['replay/success_frac_total'] = s['total_frac']
            metrics['replay/success_frac_online'] = s['online_frac']
            metrics['replay/success_episodes_online'] = s['online_success']
            metrics['replay/online_batch_frac'] = replay.last_online_frac
            log(numeric_metrics(metrics), log_step)

        if global_step % general.eval_every == 0:
            run_eval(log_step, n_updates)
            obs, info = env.reset()
            chunk_pos = chunk_len
            ep_return = 0.0   # the interrupted episode is not a finished one
            begin_episode()

        if global_step % general.save_every == 0:
            arm.save(out_dir, 'latest')

    arm.save(out_dir, 'final')
    if hasattr(arm, 'build_evaluation_controller'):
        # One final, larger evaluation so the training endpoint is less
        # noisy than a 20-episode eval. Controller arms only.
        final_step = offline_steps + global_step
        episodes = int(config.aqc.final_eval_episodes)
        controller = arm.build_evaluation_controller(final_step)
        base = (config.seed * 1000003 + final_step) % (2 ** 31)
        results = eval_chunk_in_env(
            env, arm.policy, episodes, OBS_KEY, chunk_len,
            eef_slice=eef_slice, record_video=False, selector=None,
            controller=controller, episode_seed_base=base)
        print(f'final eval ({episodes} episodes) | '
              f'return {results["mean_return"]:.2f} | '
              f'success {results["success_rate"]:.2f}')
        log({'final_eval/success_rate': results['success_rate'],
             'final_eval/mean_return': results['mean_return']}, final_step)
    env.close()
    if use_wandb:
        import wandb
        wandb.finish()
    print('Finish training')
    return history


def main(arm_cls, argv=None):
    folder = pathlib.Path(__file__).resolve().parent.parent
    return run(load_config(folder, argv), arm_cls)

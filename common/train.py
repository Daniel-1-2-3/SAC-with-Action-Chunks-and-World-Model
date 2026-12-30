""" The training loop all methods share: an offline phase on the dataset, then
    online interaction, one environment per seed, all seeds in one process.

    A method (qc.py, sqc.py, sqc_dqc.py) brings settings, init, sample, update
    and propose. Everything else is here, so methods and their bonus versions
    differ in nothing but those functions and the one line that adds the bonus.

        --bonus=on|off      the exploration bonus while collecting online
        --seeds=0,1,2
        --load=X.ckpt       skip the offline phase, start online from X
        --resume=X.ckpt     continue an interrupted offline phase from X
        --section.key=...   any setting of configs.yaml

    Written per seed under general.out_dir/seed<k>/: eval_log.csv,
    episodes.csv, metrics.jsonl. """

import csv
import json
import os
import pathlib
import pickle
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

import jax
import jax.numpy as jnp
import numpy as np

from common import bonus as jb
from common import data as jd
from common import replay as jr
from common import world_model as wm
from common.config import load_config
from common.envs import ParallelEnvs

ROOT = pathlib.Path(__file__).resolve().parents[1]
EVAL_FIELDS = ['method', 'env', 'seed', 'env_step', 'gradient_updates',
               'mean_return', 'success_rate', 'mean_episode_len',
               'wall_time_s']
EPISODE_FIELDS = ['method', 'seed', 'end_step', 'return', 'success',
                  'mean_bonus', 'frac_bonus_changed_pick',
                  'mean_disagreement']


def make_key(base, values):
    """ A random key from small integers, each folded in on its own. Bases:
        1 policy/critic step, 2 world-model step, 3 online decision, 7 eval
        decision, 11 bonus calibration. """
    key = jax.random.PRNGKey(base)
    for v in values:
        assert 0 <= int(v) < 2**32, (base, values)
        key = jax.random.fold_in(key, int(v))
    return key


def seed_keys(base, seeds, *values):
    return jnp.stack([make_key(base, (s, *values)) for s in seeds])


def wm_settings(config):
    t = config.world_model
    return {'gamma': float(t.gamma), 'chunk_len': int(config.qc.chunk_len),
            'num_dyn': int(t.num_dyn), 'num_bins': int(t.num_bins),
            'mlp_dim': int(t.mlp_dim), 'num_q': int(t.num_q),
            **{k: float(t[k]) for k in (
                'rho', 'tau', 'lr', 'enc_lr_scale', 'grad_clip_norm',
                'consistency_coef', 'reward_coef', 'value_coef',
                'entropy_coef', 'vmin', 'vmax', 'dropout')}}


# ----------------------------------------------------------------- networks

def init_state(method, seeds, cfg, wm_cfg):
    """ Every seed's parameters and optimizers, stacked on a leading axis. A
        seed's networks depend on its number alone. """
    def one(seed):
        k_agent, k_wm = jax.random.split(
            jax.random.fold_in(jax.random.PRNGKey(0), seed))
        agent, agent_opt = method.init(k_agent, cfg)
        model, model_opt = wm.init(k_wm, cfg['obs_dim'], cfg['action_dim'],
                                   wm_cfg)
        return {'qc': agent, 'wm': model,
                'opt': {'qc': agent_opt, 'wm': model_opt},
                'scale': jnp.ones((), jnp.float32)}
    return jax.tree.map(lambda *x: jnp.stack(x), *[one(s) for s in seeds])


def save_checkpoint(path, state, extra):
    with open(path, 'wb') as f:
        pickle.dump({'stacked': jax.tree.map(np.asarray, state),
                     'extra': extra}, f)


def load_checkpoint(path, like, methods):
    """ (state, extra). Fills the shape of `like`; entries of older
        checkpoints that no longer exist are dropped, a missing or misshapen
        one is an error. """
    with open(path, 'rb') as f:
        blob = pickle.load(f)
    if blob['extra']['arm'] not in methods:
        raise SystemExit(f'{path} was trained by {blob["extra"]["arm"]}; '
                         f'this method starts only from {methods}')
    # Checkpoints from before 2026-12-30 hold the critic's optimizer without
    # the network's name.
    opt = blob['stacked']['opt']['qc']['critic']
    for k in ('m', 'v'):
        if 'members' in opt[k]:
            opt[k] = {'critic': opt[k]}

    def fill(want, have, where):
        if isinstance(want, dict):
            return {k: fill(v, have[k], f'{where}/{k}')
                    for k, v in want.items()}
        if isinstance(want, list):
            assert len(want) == len(have), where
            return [fill(a, b, where) for a, b in zip(want, have)]
        assert want.shape == have.shape and want.dtype == have.dtype, (
            where, want.shape, have.shape)
        return jnp.asarray(have)
    return fill(like, blob['stacked'], ''), blob['extra']


def make_steps(method, cfg, wm_cfg):
    """ The jitted functions, over all seeds at once. """
    def agent_step(state, batch, key):
        agent, opt, parts = method.update(state['qc'], state['opt']['qc'],
                                          batch, key, cfg)
        return {**state, 'qc': agent,
                'opt': {**state['opt'], 'qc': opt}}, parts

    def wm_step(state, batch, key):
        noise = wm.make_noise(key, batch['obs'].shape[0], cfg['action_dim'],
                              wm_cfg)
        model, opt, scale, parts = wm.update(
            state['wm'], state['opt']['wm'], state['scale'], batch, noise,
            wm_cfg)
        return {**state, 'wm': model, 'scale': scale,
                'opt': {**state['opt'], 'wm': opt}}, parts

    def decide(agent, model, obs, key, w, explore):
        c, score = method.propose(agent, obs, key, cfg)
        best = jnp.argmax(score)
        if not explore:
            return c[best], {}
        d = jb.disagreement(model, obs, c, cfg['chunk_len'],
                            cfg['action_dim'])
        pick = jnp.argmax(score + w * d)
        return c[pick], {'changed': pick != best, 'bonus': (w * d).mean(),
                         'disagreement': d.mean()}

    return (jax.jit(jax.vmap(agent_step)), jax.jit(jax.vmap(wm_step)),
            jax.jit(jax.vmap(decide, in_axes=(0, 0, 0, 0, 0, None)),
                    static_argnums=5))


# -------------------------------------------------------------------- files

class SeedCSV:
    def __init__(self, path, fields, fixed):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.fields, self.fixed = path, fields, fixed
        if not path.exists():
            with open(path, 'w', newline='') as f:
                csv.DictWriter(f, fieldnames=fields).writeheader()

    def append(self, **kw):
        with open(self.path, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=self.fields).writerow(
                {**self.fixed, **kw})


class Wandb:
    """ A copy of the numbers in the local files; it can never stop a run. """

    def __init__(self, general, name):
        self.on = general.wandb_mode != 'disabled'
        if self.on:
            import wandb
            self.w = wandb
            wandb.init(project=general.wandb_project, mode=general.wandb_mode,
                       name=general.run_name or name)
            wandb.define_metric('env_step')
            wandb.define_metric('*', step_metric='env_step')

    def log(self, row, step):
        if self.on:
            try:
                self.w.log({**{k: float(v) for k, v in row.items()},
                            'env_step': int(step)})
            except Exception as e:   # noqa: BLE001
                print(f'wandb log failed (ignored): {e}', flush=True)

    def finish(self):
        if self.on:
            self.w.finish()


# ----------------------------------------------------------------- the run

def run(method, config, seeds, use_bonus, load=None, resume=None):
    g, S = config.general, len(seeds)
    out = pathlib.Path(g.out_dir)
    name = method.NAME + ('_bonus' if use_bonus else '')
    print(f'{name} | seeds {seeds} | {g.env_name} | out {out}')
    print('jax devices:', jax.devices())
    if jax.default_backend() != 'gpu' and not os.environ.get('ALLOW_CPU'):
        raise SystemExit('JAX sees no GPU (ALLOW_CPU=1 only for tests)')
    offline_steps = int(g.num_offline_steps)
    online_steps = int(g.num_online_steps)

    # data and environments
    paths = jd.files(g)
    sums = jd.checksums(paths)
    load_file = jd.make_loader(g.env_name, method.USES_GOALS)
    envs = ParallelEnvs(g.env_name, seeds, method.USES_GOALS)
    clip = not g.dataset_dir        # official QC clips only the single file
    ready = lambda p: jr.prepare_offline(load_file(p), clip_actions=clip)
    L = int(config.qc.chunk_len)
    replay = jr.SeedBatchedReplay(ready(paths[0]), S, L,
                                  capacity_cfg=int(config.qc.replay_capacity),
                                  online_capacity=online_steps + 8)
    print(f'{len(paths)} dataset file(s) of {replay.offline_size} steps, '
          f'buffer capacity {replay.capacity}')
    in_use = [0]

    def use_file_for(step):
        k = step // int(g.dataset_replace_interval) % len(paths)
        if k != in_use[0]:
            replay.replace_offline(ready(paths[k]))
            in_use[0] = k

    # networks
    cfg = method.settings(config, envs.obs_dim, envs.action_dim, envs.goal)
    wm_cfg = wm_settings(config)
    state = init_state(method, seeds, cfg, wm_cfg)
    agent_step, wm_step, decide_fn = make_steps(method, cfg, wm_cfg)
    gens = [np.random.default_rng(s) for s in seeds]
    # a stream of its own for the world model's online rows
    wm_gens = [np.random.default_rng(1_000_000_007 + s) for s in seeds]
    done_updates, cal = 0, None

    # logs
    evals = [SeedCSV(out / f'seed{s}/eval_log.csv', EVAL_FIELDS,
                     {'method': name, 'env': g.env_name, 'seed': s})
             for s in seeds]
    episodes = [SeedCSV(out / f'seed{s}/episodes.csv', EPISODE_FIELDS,
                        {'method': name, 'seed': s}) for s in seeds]
    from importlib.metadata import version
    info = {'method': method.NAME, 'bonus': use_bonus, 'seeds': seeds,
            'loaded': load or resume, 'dataset': sums,
            'versions': {k: version(k) for k in (
                'ogbench', 'mujoco', 'dm_control', 'numpy', 'jax')},
            'config': json.loads(json.dumps(dict(config.flat), default=str))}
    print('versions:', info['versions'])
    write_info = lambda: (out / 'run_info.json').write_text(
        json.dumps(info, indent=2))
    write_info()
    wandb = Wandb(g, name)
    t0 = time.time()

    def log_metrics(rows, step):
        for s, row in zip(seeds, rows):
            with open(out / f'seed{s}/metrics.jsonl', 'a') as f:
                f.write(json.dumps({'step': step, **row}) + '\n')
        wandb.log({f'seed{s}/{k}': v for s, row in zip(seeds, rows)
                   for k, v in row.items()}, step)

    def save(tag):
        extra = {'arm': method.NAME, 'seeds': seeds,
                 'n_updates': done_updates, 'replay_n_added': replay.n_added,
                 'gen_states': [r.bit_generator.state for r in gens],
                 'wm_gen_states': [r.bit_generator.state for r in wm_gens]}
        if cal is not None:
            extra['calibration'] = {k: v.tolist() for k, v in cal.items()}
        save_checkpoint(out / f'engine_{tag}.ckpt', state, extra)
        print(f'saved {out / f"engine_{tag}.ckpt"}', flush=True)

    if load or resume:
        state, extra = load_checkpoint(load or resume, state, method.LOADS)
        assert extra['seeds'] == seeds, (extra['seeds'], seeds)
        assert extra['replay_n_added'] == 0, 'not an offline checkpoint'
        done_updates = extra['n_updates']
        for r, x in zip(gens, extra['gen_states']):
            r.bit_generator.state = x
        for r, x in zip(wm_gens, extra.get('wm_gen_states', [])):
            r.bit_generator.state = x
        print(f'loaded {load or resume} ({done_updates} updates)')

    def train_step(i, phase, log_step):
        """ One update of the policy and critic, and a world-model update
            every train_every steps. """
        nonlocal state, done_updates
        rows = [{} for _ in seeds] if i % int(g.log_every) == 0 else None

        def note(prefix, parts):
            if rows is not None:
                for k, v in parts.items():
                    for row, x in zip(rows, np.asarray(v)):
                        row[f'{prefix}/{k}'] = float(x)

        t = config.world_model
        if i % int(t.train_every) == 0:
            ring, on = replay.wm_starts(int(t.batch_size), L, gens, wm_gens,
                                        float(t.online_frac))
            b = (replay.gather_windows(ring) if on is None
                 else replay.gather_windows_mixed(ring, on))
            state, parts = wm_step(state, b, seed_keys(2, seeds, phase + i))
            note('wm', parts)
        state, parts = agent_step(state, method.sample(replay, gens, cfg),
                                  seed_keys(1, seeds, phase + i))
        note('agent', parts)
        done_updates += 1
        if rows is not None:
            log_metrics(rows, log_step)

    def decide(obs, keys, explore):
        w = jnp.asarray(cal['w'] if explore else np.zeros(S), jnp.float32)
        chunk, aux = decide_fn(state['qc'], state['wm'], jnp.asarray(obs),
                               keys, w, explore)
        return (np.asarray(chunk).reshape(S, L, envs.action_dim),
                {k: np.asarray(v, np.float64) for k, v in aux.items()})

    def evaluate(step):
        """ general.eval_episodes per seed in fresh environments, whole chunks
            played, bonus off. Success: solved at any step. """
        ev = ParallelEnvs(g.env_name, seeds, False)
        n = int(g.eval_episodes)
        ret, suc, length = np.zeros((3, S, n))
        fixed = os.environ.get('FIXED_EVAL_STARTS')     # tests only
        for ep in range(n):
            first = ev.reset(seeds=[s * 100003 + step * 101 + ep
                                    for s in seeds] if fixed else None)
            obs = np.stack([first[i][0] for i in range(S)])
            alive, k = np.ones(S, bool), 0
            while alive.any():
                chunk, _ = decide(obs, seed_keys(7, seeds, step, ep, k),
                                  False)
                k += 1
                for a in range(L):
                    if not alive.any():
                        break
                    for i, o in enumerate(ev.step(chunk[:, a], alive)):
                        if o is None:
                            continue
                        obs[i] = o[0]
                        ret[i, ep] += o[1]
                        suc[i, ep] = max(suc[i, ep], o[4])
                        length[i, ep] += 1
                        alive[i] = not (o[2] or o[3])
        ev.close()
        for i, s in enumerate(seeds):
            evals[i].append(
                env_step=step, gradient_updates=done_updates,
                mean_return=round(float(ret[i].mean()), 4),
                success_rate=round(float(suc[i].mean()), 4),
                mean_episode_len=round(float(length[i].mean()), 1),
                wall_time_s=round(time.time() - t0, 1))
        wandb.log({**{f'seed{s}/eval/{k}': v[i].mean()
                      for i, s in enumerate(seeds) for k, v in (
                          ('success_rate', suc), ('mean_return', ret),
                          ('mean_episode_len', length))},
                   'eval/mean_success': suc.mean(),
                   'eval/mean_return': ret.mean()}, step)
        print(f'step {step:7d} | success per seed '
              f'{[round(float(x.mean()), 2) for x in suc]} | mean return '
              f'{ret.mean():.0f} | {time.time() - t0:.0f}s', flush=True)

    # ----------------------------------------------------------- offline
    if not load:
        for i in range(done_updates + 1, offline_steps + 1):
            use_file_for(i)
            train_step(i, 0, i)
            if i % int(g.eval_every) == 0:
                evaluate(i)
            if i % int(g.save_every) == 0:
                save('latest')
        save('offline')
        print(f'offline phase done, {done_updates} updates', flush=True)
    if online_steps == 0:
        envs.close()
        wandb.finish()
        return

    # ------------------------------------------------------------ online
    use_file_for(offline_steps)     # the file in use at the end of offline
    if use_bonus:
        cal = jb.calibrate(method.propose, state, replay, seeds,
                           float(config.bonus.beta), cfg, make_key)
        info['bonus_calibration'] = {k: v.tolist() for k, v in cal.items()}
        write_info()
        print('bonus calibration:', info['bonus_calibration'], flush=True)

    first = envs.reset(seeds=seeds)
    obs = np.stack([first[i][0] for i in range(S)])
    rep = [first[i][1] for i in range(S)]
    pos = np.full(S, L)                     # position in the current chunk
    chunks = np.zeros((S, L, envs.action_dim), np.float32)
    fresh = lambda: {'ret': 0.0, 'suc': False, 'n': 0, 'changed': 0.0,
                     'bonus': 0.0, 'disagreement': 0.0}
    ep = [fresh() for _ in seeds]
    decisions = 0
    for step in range(1, online_steps + 1):
        if (pos >= L).any():
            # Computed for every seed, used by those whose chunk is over.
            new, aux = decide(obs, seed_keys(3, seeds, decisions), use_bonus)
            decisions += 1
            for i in np.flatnonzero(pos >= L):
                chunks[i], pos[i] = new[i], 0
                ep[i]['n'] += 1
                for k, v in aux.items():
                    ep[i][k] += float(v[i])
        act = chunks[np.arange(S), pos]
        pos += 1
        outs = envs.step(act)
        nxt = np.stack([o[0] for o in outs])
        term = np.array([o[2] for o in outs])
        trunc = np.array([o[3] for o in outs])
        extra = {}
        if method.USES_GOALS:
            extra = {'rep': np.stack(rep),
                     'next_rep': np.stack([o[5] for o in outs])}
        replay.add_batch(obs, act, np.array([o[1] for o in outs]), nxt, term,
                         trunc, **extra)
        rep = [o[5] for o in outs]
        for i, o in enumerate(outs):
            ep[i]['ret'] += o[1]
            ep[i]['suc'] |= o[4]
        over = np.flatnonzero(term | trunc)
        for i in over:
            e, n = ep[i], max(ep[i]['n'], 1)
            row = {'return': round(e['ret'], 4), 'success': int(e['suc']),
                   'mean_bonus': round(e['bonus'] / n, 6),
                   'frac_bonus_changed_pick': round(e['changed'] / n, 4),
                   'mean_disagreement': round(e['disagreement'] / n, 9)}
            episodes[i].append(end_step=step, **row)
            wandb.log({f'seed{seeds[i]}/episode/{k}': v
                       for k, v in row.items()}, offline_steps + step)
            ep[i], pos[i] = fresh(), L
        for i, (o, r) in envs.reset(over).items():
            nxt[i], rep[i] = o, r
        obs = nxt
        if step >= int(g.start_training):
            train_step(step, 50_000_000, offline_steps + step)
        if step % int(g.eval_every) == 0:
            evaluate(offline_steps + step)
        if step % int(g.save_every) == 0:
            save('latest')
    save('final')
    envs.close()
    wandb.finish()
    print('RUN DONE', flush=True)


def main(method):
    own = {'--bonus': None, '--seeds': '0,1,2', '--load': None,
           '--resume': None}
    rest = []
    for a in sys.argv[1:]:
        k, _, v = a.partition('=')
        if k in own:
            own[k] = v
        else:
            rest.append(a)
    if own['--bonus'] not in ('on', 'off'):
        raise SystemExit('say --bonus=on or --bonus=off')
    run(method, load_config(ROOT, rest),
        [int(s) for s in own['--seeds'].split(',')], own['--bonus'] == 'on',
        load=own['--load'], resume=own['--resume'])

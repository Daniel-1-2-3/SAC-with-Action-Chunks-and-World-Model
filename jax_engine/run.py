""" The JAX engine's training loop: offline then online, seeds batched in
    one process, mirroring sac_chunked/experiment.py run() (:187-443) --
    same update cadence, same episode bookkeeping, same eval protocol
    (chunked, bonus always off, success = any step's info['success']),
    same EvalCSV fields.

    Deliberate differences from the reference, all stated here and in
    JAX_PORT_REPORT.md:
      - MuJoCo runs in one subprocess per seed, stepped in parallel;
        evaluation uses SEPARATE env processes (the brief's instruction),
        so an eval does NOT abort the training episode as the reference's
        shared env does.
      - Candidate/flow noises and dropout come from jax keys split per
        seed and per use (B1/B2 check seed independence).
      - The selector is evaluated for every seed whenever ANY seed is at a
        chunk boundary (vmap needs one shape); a seed consumes the fresh
        chunk only at its own boundary, drawing its candidate noise from a
        per-seed, per-decision key, so the extra evaluations change no
        seed's stream.

    Per-seed logs under <out_dir>/seed<k>/: eval_log.csv (the reference's
    fields) and episodes.csv (end_step, return, success_ever, beta_active,
    mean_bonus, frac_bonus_changed_pick) -- the kill test's local record.
"""

import csv
import multiprocessing as mp
import os
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from jax_engine import engine as je
from jax_engine import nets as jn
from jax_engine import novelty as jnov
from jax_engine import replay as jr
from jax_engine import select as js
from jax_engine import wm as jwm

OFFICIAL_HASHES = {
    'cube-triple-play-v0.npz':
        '4e09a9f5ba7eaba59350dbef7e85887b9a2746490c69eaa83af34a3f9029202b',
    'cube-triple-play-v0-val.npz':
        'bd6cb3817fc464d7afc50bd90d766f353bc5b8d097579c70afe680a9aa0404a6',
    # hard2 tasks, downloaded from the official OGBench server
    # (rail.eecs.berkeley.edu) on 2026-12-18 and hashed locally:
    'puzzle-4x4-play-v0.npz':
        '396a029c4c347498eed3e21cd85f99c72c56f786e84c29787715808f27cdfe8a',
    'puzzle-4x4-play-v0-val.npz':
        '472324d739ed9d029600fd112738d2602b15a7a3039d03ce91265b65c5943d4d',
    'cube-quadruple-play-v0.npz':
        '31053b04f5adbedaf9a5abef467057b2c216b0b3f8664cf3137b9891ee32a6ed',
    'cube-quadruple-play-v0-val.npz':
        '96ae20f4c7ffe673520c69f2c0339a746f7eac019bb15a92f2898fb8e1785d1d',
}

# qc: official QC (best-of-n), no world model. qc_wm: the same QC training
# plus world-model training, bonus off -- the QC baseline that qc_explore
# branches against. qc_explore: qc_wm plus the novelty bonus on the N
# BC-flow candidates' critic scores during collection. qc_sqc: qc_wm until
# chunk.sqc_switch_step online steps, then SQC (no bonus), one run throughout.
QC_ARMS = ('qc', 'qc_wm', 'qc_explore', 'qc_sqc')
EXPLORE_ARMS = ('explore_v1', 'qc_explore')

EVAL_CSV_FIELDS = [
    'arm', 'env', 'seed', 'chunk_len', 'env_step', 'gradient_updates',
    'mean_return', 'success_rate', 'coherence', 'mean_episode_len',
    'wall_time_s',
]
EPISODE_CSV_FIELDS = [
    'arm', 'seed', 'end_step', 'return', 'success_ever', 'beta_active',
    'mean_bonus', 'frac_bonus_changed_pick',
]

# ------------------------------------------------------------ RNG keys
# jax.random.fold_in takes uint32 data: any value above 2**32 - 1 raises
# OverflowError (the step-500k eval crash of 2026-12-12: the old eval index
# 7_000_000 + step*10_000 + ... exceeded 2**32 from step ~429,497). Every
# derivation goes through _folded_key, which folds each component
# SEPARATELY (never a composite that grows with step*anything) and checks
# the bound loudly. The training and collection derivations are bit-for-bit
# the pre-crash ones, so a resumed run continues on identical keys.

_UINT32_MAX = 2**32 - 1


def _folded_key(base, values):
    key = jax.random.PRNGKey(base)
    for v in values:
        v = int(v)
        if not 0 <= v <= _UINT32_MAX:
            raise ValueError(
                f'fold_in component {v} outside [0, 2**32-1]; key base '
                f'{base}, components {tuple(int(x) for x in values)}')
        key = jax.random.fold_in(key, v)
    return key


def train_step_key(base, seed, phase_plus_step):
    """ The qc (base 1) / wm (base 2) update keys: fold(seed) then
        fold(phase_key + step). Max value in the kill test:
        50,000,000 + 500,000 online, or 1,000,000 offline -- safe. """
    return _folded_key(base, (seed, phase_plus_step))


def collect_decision_key(seed, decision_index):
    """ Online collection decisions (base 3): the per-run decision counter,
        at most one per online step (<= 500,000). """
    return _folded_key(3, (seed, decision_index))


def eval_decision_key(seed, step, ep, dcount):
    """ Eval decisions: base 7 (its own stream, so no overlap with the
        collection counter is possible), folding step, episode and
        within-episode decision SEPARATELY -- each stays far below 2**32
        (step <= 1.5M, ep < eval_episodes, dcount <= episode length /
        chunk_len). Replaces the overflowing composite index. """
    return _folded_key(7, (seed, step, ep, dcount))


# ----------------------------------------------------------- env subprocess

def _env_worker(conn, general_dict, noise_dict, seed, with_dataset):
    """ Runs in a subprocess: builds the OGBench env and serves reset/step.
        Only the dataset worker loads the offline npz; the rest build
        env_only.

        noise_dict is unused. It stays in the signature so a run started
        before the execution-noise wrapper was removed can still spawn its
        eval workers from this file. """
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import types

    general_dict = dict(general_dict)
    general_dict['seed_from_offline'] = bool(with_dataset)
    general = types.SimpleNamespace(**general_dict)
    dataset_folder = general.dataset_path or None
    import ogbench

    from helpers.ogbench_methods import OGBenchMethods
    if general.seed_from_offline and not general.dataset_dir:
        env, dataset, _ = OGBenchMethods.load_ogbench(
            general.env_name, dataset_folder=dataset_folder)
    else:
        # dataset_dir mode: the main process loads the dataset files
        # (shard_paths / load_shard in run()).
        env = ogbench.make_env_and_datasets(general.env_name,
                                            env_only=True)
        dataset = None
    env.action_space.seed(seed)
    if with_dataset:
        conn.send({k: np.asarray(v) for k, v in dataset.items()}
                  if dataset is not None else None)
    else:
        conn.send((env.observation_space.shape[0],
                   env.action_space.shape[0]))

    while True:
        cmd, arg = conn.recv()
        if cmd == 'reset':
            obs, info = env.reset(seed=arg) if arg is not None \
                else env.reset()
            conn.send(np.asarray(obs, np.float32))
        elif cmd == 'step':
            next_obs, reward, terminated, truncated, info = env.step(arg)
            out = (np.asarray(next_obs, np.float32), float(reward),
                   bool(terminated), bool(truncated),
                   bool(info.get('success', False)))
            conn.send(out)
        elif cmd == 'close':
            env.close()
            conn.close()
            return


class ParallelEnvs:
    """ One subprocess env per seed, stepped in parallel. """

    def __init__(self, general, seeds, with_dataset_from_first=False):
        ctx = mp.get_context('spawn')
        gd = dict(vars(general)) if not isinstance(general, dict) \
            else dict(general)
        self.conns, self.procs = [], []
        self.dataset = None
        for i, s in enumerate(seeds):
            parent, child = ctx.Pipe()
            want_ds = with_dataset_from_first and i == 0
            p = ctx.Process(target=_env_worker,
                            args=(child, gd, None, int(s), want_ds),
                            daemon=True)
            p.start()
            self.conns.append(parent)
            self.procs.append(p)
        first = self.conns[0].recv()
        if with_dataset_from_first:
            self.dataset = first
            self.obs_dim = None
        else:
            self.obs_dim, self.action_dim = first
        for c in self.conns[1:]:
            c.recv()

    def reset(self, seeds=None):
        for i, c in enumerate(self.conns):
            c.send(('reset', None if seeds is None else int(seeds[i])))
        return np.stack([c.recv() for c in self.conns])

    def reset_some(self, idxs, seeds=None):
        for j, i in enumerate(idxs):
            self.conns[i].send(
                ('reset', None if seeds is None else int(seeds[j])))
        return {i: self.conns[i].recv() for i in idxs}

    def step(self, actions, alive=None):
        """ actions (S, A); alive: bool per seed (finished eval envs are
            skipped). Returns lists aligned with seeds (None where dead). """
        live = [i for i in range(len(self.conns))
                if alive is None or alive[i]]
        for i in live:
            self.conns[i].send(('step', np.asarray(actions[i],
                                                   np.float32)))
        out = [None] * len(self.conns)
        for i in live:
            out[i] = self.conns[i].recv()
        return out

    def close(self):
        for c in self.conns:
            try:
                c.send(('close', None))
            except OSError:
                pass
        for p in self.procs:
            p.join(timeout=10)


def temporal_coherence(positions, stride=5):
    """ QC's action-coherency proxy (their Figure 4, right): mean L2 distance
        between end-effector positions `stride` steps apart. Jitter and pauses
        drive it down, committed motion drives it up. Higher is better, and it
        is the single number that says whether the chunk distribution is
        actually coherent or just open-loop noise.

        positions: (T, 3) array of end-effector xyz over one episode. """
    pos = np.asarray(positions, dtype=np.float32)
    if len(pos) <= stride:
        return 0.0
    deltas = pos[stride:] - pos[:-stride]
    return float(np.linalg.norm(deltas, axis=-1).mean())


# ------------------------------------------------------------------ logging

class SeedCSV:
    def __init__(self, path, fields, fixed):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fields = fields
        self.fixed = fixed
        if not self.path.exists():
            with open(self.path, 'w', newline='') as f:
                csv.DictWriter(f, fieldnames=fields).writeheader()

    def append(self, **kw):
        row = dict(self.fixed)
        row.update(kw)
        with open(self.path, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=self.fields).writerow(row)


# ----------------------------------------------------------------- the run

def cfgs_from_config(config, action_dim):
    c, t = config.chunk, config.tdmpc
    qc_cfg = {'alpha': float(c.alpha), 'flow_steps': int(c.flow_steps),
              'q_agg': str(c.q_agg), 'chunk_len': int(c.chunk_len),
              'action_dim': int(action_dim), 'lr': float(c.lr),
              'critic_target_tau': float(c.critic_target_tau),
              'hidden_dim': int(c.hidden_dim),
              'num_layers': int(c.num_layers), 'ensemble': int(c.ensemble),
              'gamma': float(c.gamma),
              'n_samples': int(c.qc_num_samples)}
    wm_cfg = {'gamma': float(c.gamma), 'chunk_len': int(c.chunk_len),
              'q_mode': str(t.q_mode), 'rho': float(t.rho),
              'tau': float(t.tau), 'lr': float(t.lr),
              'enc_lr_scale': float(t.enc_lr_scale),
              'grad_clip_norm': float(t.grad_clip_norm),
              'consistency_coef': float(t.consistency_coef),
              'reward_coef': float(t.reward_coef),
              'value_coef': float(t.value_coef),
              'entropy_coef': float(t.entropy_coef),
              'vmin': float(t.vmin), 'vmax': float(t.vmax),
              'num_bins': int(t.num_bins), 'mlp_dim': int(t.mlp_dim),
              'num_q': int(t.num_q), 'dropout': float(t.dropout)}
    return qc_cfg, wm_cfg


def shard_paths(general):
    """ dataset_dir mode: the dataset files in use, in rotation order --
        sorted by name, -val files excluded, the first num_datasets (the
        official QC main.py:86-88 / horizon-reduction rule). """
    import glob
    paths = [p for p in sorted(glob.glob(
        os.path.join(os.path.expanduser(general.dataset_dir), '*.npz')))
        if not p.endswith('-val.npz')]
    if int(general.num_datasets):
        paths = paths[:int(general.num_datasets)]
    assert paths, f'no dataset files in {general.dataset_dir}'
    return paths


def make_shard_loader(env_name):
    """ Loads one dataset file exactly as ogbench.make_env_and_datasets
        builds its TRAIN split for a singletask env (ogbench 1.2.2
        utils.py: load_dataset with add_info, relabel_dataset with the
        task's env, info keys removed) -- without the per-file -val
        file, which training never reads. """
    import ogbench
    from ogbench.utils import load_dataset, relabel_dataset
    splits = env_name.split('-')
    assert 'singletask' in splits, env_name
    pos = splits.index('singletask')
    task_env_name = '-'.join(splits[:pos - 1] + splits[pos:])
    task_env = ogbench.make_env_and_datasets(env_name, env_only=True)

    def load(path):
        ds = load_dataset(path, ob_dtype=np.float32,
                          action_dtype=np.float32, compact_dataset=False,
                          add_info=True)
        relabel_dataset(task_env_name, task_env, ds)
        for k in ('qpos', 'qvel', 'button_states'):
            ds.pop(k, None)
        return ds
    return load


def hash_gate(general):
    """ Print path + sha256 of the dataset files in use; refuse a mismatch
        against the official hashes. JAX_ENGINE_ALLOW_UNOFFICIAL_DATA=1
        downgrades the refusal to a loud warning (local smoke only).
        Returns {filename: sha256} of the files it checked. """
    name = general.env_name.split('-singletask')[0] + '-v0' \
        if '-singletask' in general.env_name else general.env_name
    base = pathlib.Path(general.dataset_path) if general.dataset_path \
        else pathlib.Path('~/.ogbench/data').expanduser()
    checked = 0
    hashes = {}
    for fname, expected in OFFICIAL_HASHES.items():
        if not fname.startswith(name):
            continue
        path = base / fname
        if not path.exists():
            continue
        import hashlib
        with open(path, 'rb') as f:
            h = hashlib.sha256(f.read()).hexdigest()
        print(f'dataset {path} sha256 {h}')
        if h != expected:
            msg = (f'dataset hash mismatch for {fname}: expected '
                   f'{expected}')
            if os.environ.get('JAX_ENGINE_ALLOW_UNOFFICIAL_DATA'):
                print(f'WARNING: {msg} -- continuing because '
                      f'JAX_ENGINE_ALLOW_UNOFFICIAL_DATA is set. '
                      f'NOT A RESULT RUN.')
            else:
                raise SystemExit(msg)
        hashes[fname] = h
        checked += 1
    if general.dataset_dir:
        # No published hashes exist for the 100M-size files: hash and
        # record every file in use (run_info.json) so a result run's data
        # is pinned after the fact.
        import hashlib
        for path in shard_paths(general):
            with open(path, 'rb') as f:
                h = hashlib.sha256(f.read()).hexdigest()
            print(f'dataset {path} sha256 {h}')
            hashes[os.path.basename(path)] = h
        return hashes
    if checked == 0:
        print(f'hash gate: no official hash covers env {general.env_name} '
              f'under {base} -- NOT A RESULT RUN.')
    return hashes


def run(config, arm_name, seeds, out_dir, load_ckpt=None,
        resume_offline=False):
    """ arm_name: 'control' (beta 0), 'explore_v1' (the recovered Sep 15
        bonus) or 'qc' (official QC, actor_type 'best-of-n': BC-flow
        candidates ranked by the online critic for acting and the TD
        target, critic + BC flow losses only, no distillation, no world
        model, beta 0). seeds: the seed numbers batched in this process.
        load_ckpt: an OFFLINE checkpoint to branch from -- restores every
        seed's parameters, optimizer states, scale, novelty EMA, replay
        generators and bandit state, skips the offline phase, and runs the
        online phase (the kill test's branch mode). With resume_offline the
        offline PHASE continues instead, from update n_updates+1 to
        num_offline_steps -- same step indices, same keys, same generator
        draws as an uninterrupted run (the crash-recovery mode). """
    assert arm_name in ('control', 'explore_v1') + QC_ARMS, arm_name
    general = config.general
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    S = len(seeds)
    chunk_len = int(config.chunk.chunk_len)
    beta = float(config.wm_explore.beta) if arm_name in EXPLORE_ARMS \
        else 0.0
    num_dyn = int(config.wm_explore.num_dyn)
    print('jax devices:', jax.devices())
    on_gpu = any(d.platform == 'gpu' for d in jax.devices())
    if not on_gpu and not os.environ.get('JAX_ENGINE_ALLOW_CPU'):
        raise SystemExit('no GPU visible to JAX; set JAX_ENGINE_ALLOW_CPU=1 '
                         'only for local script tests')
    dataset_hashes = hash_gate(general)

    envs = ParallelEnvs(general, seeds, with_dataset_from_first=True)
    probe = ParallelEnvs(general, seeds[:1])
    obs_dim, action_dim = probe.obs_dim, probe.action_dim
    probe.close()
    shards = shard_paths(general) if general.dataset_dir else None
    if shards:
        load_shard = make_shard_loader(general.env_name)
        shard_interval = int(general.dataset_replace_interval)
        assert shard_interval > 0, 'dataset_dir needs a replace interval'
        print(f'dataset_dir mode: {len(shards)} files, swapped every '
              f'{shard_interval} offline steps: '
              + ', '.join(os.path.basename(p) for p in shards))
        dataset = load_shard(shards[0])
    else:
        dataset = envs.dataset
    assert dataset is not None, 'no offline dataset'

    qc_cfg, wm_cfg = cfgs_from_config(config, action_dim)
    offline = jr.prepare_offline(dataset, clip_actions=not shards)
    online_cap = int(general.num_online_steps) + 8
    replay = jr.SeedBatchedReplay(
        offline, S, chunk_len, capacity_cfg=int(config.chunk.replay_capacity),
        online_capacity=online_cap)
    print(f'Seeded replay with {replay.offline_size} offline transitions | '
          f'capacity {replay.capacity} | seeds {list(seeds)}')

    stacked = je.init_stacked(seeds, obs_dim, action_dim, qc_cfg, wm_cfg,
                              num_dyn)
    qc_step, wm_step = je.make_update_fns(qc_cfg, wm_cfg,
                                          track_novelty=(beta > 0.0))
    sqc_step = qc_step
    if arm_name in QC_ARMS:
        # Official QC (actor_type 'best-of-n'): BC-flow TD target with
        # best-of-N selection, no distillation, no world model. The maker
        # above still built the control qc_step; replacing the binding here
        # keeps the control/explore construction path untouched.
        qc_step = je.make_qc_bestofn_update_fn(qc_cfg)
    novelty_mode = str(config.wm_explore.novelty_mode)
    if novelty_mode not in ('disagreement', 'ref_ratio'):
        raise ValueError(
            f"wm_explore.novelty_mode={novelty_mode!r}: the JAX engine "
            f"implements 'disagreement' and 'ref_ratio'")
    if novelty_mode == 'disagreement' \
            and float(config.wm_explore.nu_cap) != 1.0:
        raise ValueError(
            f"wm_explore.nu_cap={config.wm_explore.nu_cap!r} is unused "
            f"under novelty_mode 'disagreement'; only the default 1.0 is "
            f"accepted there")
    sel_cfg = {'n_candidates': int(config.chunk.select_n), 'beta': beta,
               'nu_cap': float(config.wm_explore.nu_cap),
               'novelty_mode': novelty_mode}
    if arm_name in QC_ARMS:
        # Acting = the training policy: N BC-flow samples, online-critic
        # argmax (acfql.py:180-203). chunk.select_n is not read by this
        # arm; chunk.qc_num_samples is N for acting AND the TD target.
        sel_cfg['candidate_source'] = 'bc'
        sel_cfg['n_candidates'] = int(config.chunk.qc_num_samples)
    # Long-lookahead novelty (jax_engine/novelty.py). 0 = the 5-step bonus;
    # nothing below that is guarded by nov_discount runs then.
    nov_horizon = int(config.wm_explore.novelty_horizon_steps)
    nov_discount = 0.0
    if nov_horizon and arm_name == 'qc_explore':
        if nov_horizon <= chunk_len or novelty_mode != 'disagreement':
            raise ValueError('novelty_horizon_steps must exceed chunk_len '
                             "and needs novelty_mode 'disagreement'")
        nov_discount = 1.0 - chunk_len / nov_horizon
        qc_step = je.make_qc_bestofn_update_fn(qc_cfg,
                                               return_next_chunk=True)
        nov_step = jnov.make_update_fn(nov_discount, qc_cfg)
    elif nov_horizon:
        raise ValueError('novelty_horizon_steps needs --arm=qc_explore')
    nov_cal = {'d0': None, 'ratio': None}
    select_fn = je.make_select_fn(qc_cfg, sel_cfg)
    # arm qc_sqc: updates up to and including online step sqc_switch are
    # QC's; from the next one on, updates, collection and eval are SQC's.
    sqc_switch = int(config.chunk.sqc_switch_step)
    sqc_stage = [False]
    if arm_name == 'qc_sqc':
        if not int(general.start_training) <= sqc_switch \
                < int(general.num_online_steps):
            raise ValueError('--arm=qc_sqc needs start_training <= '
                             'chunk.sqc_switch_step < num_online_steps')
        actor_step = je.make_background_actor_fn(qc_cfg)
        sqc_select_fn = je.make_select_fn(
            qc_cfg, {'n_candidates': int(config.chunk.select_n), 'beta': 0.0})
    elif sqc_switch:
        raise ValueError('chunk.sqc_switch_step needs --arm=qc_sqc')
    e = config.wm_explore
    controller = str(e.controller)
    if controller == 'bandit':
        bandits = [js.EpisodeBandit(int(e.bandit_window),
                                    float(e.bandit_c)) for _ in seeds]
    elif controller == 'always':
        # Bonus gate 1 for every collection episode; no bandit is created,
        # consulted or updated. Eval stays bonus-off (collecting=False
        # never reads the gate).
        bandits = [js.AlwaysOn() for _ in seeds]
    else:
        raise ValueError(
            f"wm_explore.controller={controller!r}: the JAX engine "
            f"implements 'bandit' and 'always'")
    gens = [np.random.default_rng(int(s)) for s in seeds]
    # wm_explore.wm_online_frac: share of each WORLD-MODEL window batch
    # forced onto this seed's online data. The online start rows come from
    # these DEDICATED per-seed generators (used for nothing else), so the
    # shared `gens` advance identically whatever the fraction is and every
    # QC draw stays bitwise unchanged (see replay.wm_starts).
    wm_online_frac = float(config.wm_explore.wm_online_frac)
    assert 0.0 <= wm_online_frac <= 1.0, wm_online_frac
    wm_online_min_rows = int(config.wm_explore.wm_online_min_rows)
    assert wm_online_min_rows >= 0, wm_online_min_rows
    wm_gens = [np.random.default_rng(1_000_000_007 + int(s)) for s in seeds]

    # Bonus diagnostics (the robomimic brief's Part 4): LOG-ONLY, built
    # only when JAX_ENGINE_BONUS_DIAG is set for a control/explore_v1 run.
    # Everything it computes runs in its own jitted functions on the same
    # inputs the decision path consumed; its only RNGs are dedicated ones
    # (see jax_engine/diag.py). With the env var unset, nothing below
    # changes and no file is touched.
    diag = None
    if os.environ.get('JAX_ENGINE_BONUS_DIAG') \
            and arm_name in ('control', 'explore_v1'):
        from jax_engine import diag as jdg
        diag = jdg.BonusDiag(
            out_dir, seeds, qc_cfg, wm_cfg, chunk_len, action_dim,
            int(config.chunk.select_n), float(config.wm_explore.beta),
            offline, lambda s, j: _folded_key(11, (s, j)), None)

    eval_csvs = [SeedCSV(out_dir / f'seed{s}' / 'eval_log.csv',
                         EVAL_CSV_FIELDS,
                         {'arm': arm_name, 'env': general.env_name,
                          'seed': int(s), 'chunk_len': chunk_len})
                 for s in seeds]
    # mean_cand_disagreement is appended (at the END, so old readers
    # still work) only for bonus-scoring runs; control's episodes.csv
    # keeps its exact old shape.
    ep_fields = EPISODE_CSV_FIELDS + (['mean_cand_disagreement']
                                      if beta > 0.0 else [])
    ep_csvs = [SeedCSV(out_dir / f'seed{s}' / 'episodes.csv',
                       ep_fields,
                       {'arm': arm_name, 'seed': int(s)}) for s in seeds]
    eef_slice = tuple(config.chunk.eef_slice)
    # chunk.eef_slice is an end-effector position, measured on the cube
    # envs; on any other env (puzzle-*) those observation columns are
    # something else entirely, so the coherence column is left blank
    # rather than written with a meaningless number.
    coh_on = general.env_name.startswith('cube')
    import json
    from importlib.metadata import version
    versions = {k: version(k) for k in ('ogbench', 'mujoco', 'dm_control',
                                        'gymnasium', 'numpy', 'jax')}
    print('versions:', versions)
    with open(out_dir / 'run_info.json', 'w') as f:
        json.dump({'arm': arm_name, 'seeds': list(map(int, seeds)),
                   'env_name': general.env_name,
                   'dataset_hashes': dataset_hashes,
                   'versions': versions,
                   'num_online_steps': int(general.num_online_steps),
                   'num_offline_steps': int(general.num_offline_steps),
                   'chunk_alpha': float(config.chunk.alpha),
                   'qc_num_samples': int(config.chunk.qc_num_samples),
                   'sqc_switch_step': sqc_switch,
                   'engine': 'jax'}, f, indent=2)
    start_time = time.time()
    n_updates = 0

    metrics_files = [out_dir / f'seed{s}' / 'metrics.jsonl' for s in seeds]
    for p in metrics_files:
        p.parent.mkdir(parents=True, exist_ok=True)

    # novelty_mode 'disagreement' calibration state: the fixed per-seed
    # weight w = beta * sigma_Q0 / d0, computed ONCE when online training
    # starts (or restored from a checkpoint that carries it) and never
    # updated. cal['w'] is a (S,) float32 jnp array once set.
    cal = {'w': None, 'd0': None, 'sigma_Q0': None,
           'n_states': 0, 'restored': False}
    CAL_STATES = 4096
    CAL_CHUNK = 256
    CAL_KEY_BASE = 11            # fold_in base, used for nothing else

    def calibrate():
        """ d0: mean candidate path-disagreement, sigma_Q0: mean critic
            candidate-score std, over CAL_STATES states drawn uniformly
            (with replacement) from the OFFLINE dataset rows
            [0, offline_size) of the shared buffer -- at online start no
            ring slot is overwritten, so these are exactly the dataset
            rows. Candidates come from the same scoring path as
            collection (score_candidates: one-step actor, clip, q_agg) on
            the networks as loaded, before any online update. Randomness
            is DEDICATED (trap 1): numpy default_rng(2_000_000_033 +
            seed) for the state rows, fold_in base CAL_KEY_BASE for the
            candidate noise; neither touches gens/wm_gens or any
            existing key stream. Float32 throughout (the scoring path's
            dtype). """
        n = sel_cfg['n_candidates']
        chunk_dim = action_dim * chunk_len

        def one_state(qc_p, wm_p, state, key):
            noise = jax.random.normal(key, (n, chunk_dim))
            if sel_cfg.get('candidate_source', 'actor') == 'bc':
                # qc_explore: the same BC-flow candidates collection scores.
                cands, _, cs = js.score_candidates_bc(
                    qc_p, state, noise, qc_cfg['q_agg'],
                    qc_cfg['flow_steps'])
            else:
                cands, _, cs = js.score_candidates(qc_p, state, noise,
                                                   qc_cfg['q_agg'])
            feat_n = jnp.broadcast_to(state.reshape(1, -1),
                                      (n, state.shape[-1]))
            acts = cands.reshape(n, chunk_len, action_dim)
            d = jwm.path_disagreement(wm_p, jn.encode(wm_p, feat_n), acts)
            return d.mean(), cs.std()

        per_chunk = jax.jit(jax.vmap(jax.vmap(one_state,
                                              in_axes=(None, None, 0, 0)),
                                     in_axes=(0, 0, 0, 0)))
        rngs = [np.random.default_rng(2_000_000_033 + int(s))
                for s in seeds]
        rows = np.stack([r.integers(0, replay.offline_size, CAL_STATES)
                         for r in rngs])                     # (S, N)
        d_sum = np.zeros(S, np.float64)
        s_sum = np.zeros(S, np.float64)
        used = 0
        for c0 in range(0, CAL_STATES, CAL_CHUNK):
            idx = rows[:, c0:c0 + CAL_CHUNK]
            states_c = jnp.stack([replay.shared['obs'][idx[i]]
                                  for i in range(S)])
            keys = jnp.stack([
                jnp.stack([_folded_key(CAL_KEY_BASE, (int(s), c0 + j))
                           for j in range(idx.shape[1])])
                for s in seeds])
            d_c, s_c = per_chunk(stacked['qc'], stacked['wm'], states_c,
                                 keys)
            d_sum += np.asarray(d_c, np.float64).sum(axis=1)
            s_sum += np.asarray(s_c, np.float64).sum(axis=1)
            used += idx.shape[1]
        d0 = (d_sum / used).astype(np.float32)
        sigma_q0 = (s_sum / used).astype(np.float32)
        if not np.isfinite(d0).all() or (d0 <= 0).any() \
                or not np.isfinite(sigma_q0).all():
            raise ValueError(
                f'calibration failed: d0 must be finite and > 0 and '
                f'sigma_Q0 finite; got d0={d0.tolist()} '
                f'sigma_Q0={sigma_q0.tolist()} over {used} states')
        w = (beta * sigma_q0 / d0).astype(np.float32)
        cal.update(w=jnp.asarray(w, jnp.float32), d0=d0,
                   sigma_Q0=sigma_q0, n_states=used, restored=False)
        _log_calibration('calibrated')

    def _log_calibration(how):
        print(f'novelty calibration ({how}): '
              + '  '.join(f'seed{int(s)}: w={float(cal["w"][i]):.6g} '
                          f'd0={float(cal["d0"][i]):.6g} '
                          f'sigma_Q0={float(cal["sigma_Q0"][i]):.6g}'
                          for i, s in enumerate(seeds))
              + f'  ({cal["n_states"]} calibration states per seed)',
              flush=True)
        import json as _json
        for i, s in enumerate(seeds):
            row = {'step': int(general.num_offline_steps),
                   'calibration/w': float(cal['w'][i]),
                   'calibration/d0': float(cal['d0'][i]),
                   'calibration/sigma_Q0': float(cal['sigma_Q0'][i]),
                   'calibration/n_states': CAL_STATES,
                   'calibration/n_used': int(cal['n_states']),
                   'calibration/restored': int(cal['restored'])}
            with open(metrics_files[i], 'a') as f:
                f.write(_json.dumps(row) + '\n')
        wlog({f'seed{int(s)}/calibration/{k}': v
              for i, s in enumerate(seeds)
              for k, v in (('w', float(cal['w'][i])),
                           ('d0', float(cal['d0'][i])),
                           ('sigma_Q0', float(cal['sigma_Q0'][i])))},
             int(general.num_offline_steps))
        info_path = out_dir / 'run_info.json'
        info = _json.loads(info_path.read_text())
        info['calibration'] = {
            str(int(s)): {'w': float(cal['w'][i]),
                          'd0': float(cal['d0'][i]),
                          'sigma_Q0': float(cal['sigma_Q0'][i])}
            for i, s in enumerate(seeds)}
        info['calibration_n_states'] = CAL_STATES
        info['calibration_n_used'] = int(cal['n_states'])
        info_path.write_text(_json.dumps(info, indent=2))

    def pretrain_novelty(steps):
        """ Before the first online step: train the future-novelty critic
            on the offline data with the policy, task critic and world model
            frozen, then set the bonus scale. ratio makes the full novelty
            spread the candidates exactly as far apart as the 5-step bonus
            does on average, so horizons differ in WHICH chunks they favour
            and not in how hard they push. All randomness is dedicated. """
        nonlocal stacked
        d0 = jnp.asarray(cal['d0'], jnp.float32)
        nov_cal['d0'] = d0
        states = [jnov.init(_folded_key(12, (int(s),)), obs_dim, qc_cfg)
                  for s in seeds]
        nov = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
        rngs = [np.random.default_rng(3_000_000_019 + int(s)) for s in seeds]
        next_fn = jnov.make_next_chunk_fn(qc_cfg)
        bs = int(config.chunk.batch_size)
        t0 = time.time()
        for j in range(1, steps + 1):
            b = replay.gather_chunks(replay.starts(bs, chunk_len, rngs),
                                     qc_cfg['gamma'])
            keys = jnp.stack([_folded_key(13, (int(s), j)) for s in seeds])
            nxt = next_fn(stacked['qc'], b['next_obs'], keys)
            nov, parts = nov_step(nov, stacked['wm'], b, nxt, d0)
            if j % max(steps // 10, 1) == 0:
                print(f'novelty pretraining {j}/{steps}  '
                      + '  '.join(f'{k} {np.asarray(parts[k]).round(4)}'
                                  for k in ('loss', 'future_mean',
                                            'target_mean'))
                      + f'  {time.time() - t0:.0f}s', flush=True)
        stacked = {**stacked, 'nov': nov}

        n = sel_cfg['n_candidates']

        def one(nv, qc_p, wm_p, state, key, d):
            cands, _, _ = js.score_candidates_bc(
                qc_p, state, jax.random.normal(
                    key, (n, action_dim * chunk_len)),
                qc_cfg['q_agg'], qc_cfg['flow_steps'])
            return jnov.spread_stats(nv, wm_p, state, cands, d, qc_cfg)

        fn = jax.jit(jax.vmap(jax.vmap(one, (None, None, None, 0, 0, None)),
                              (0, 0, 0, 0, 0, 0)))
        rows = np.stack([r.integers(0, replay.offline_size, CAL_STATES)
                         for r in rngs])
        tot = {}
        for c0 in range(0, CAL_STATES, CAL_CHUNK):
            idx = rows[:, c0:c0 + CAL_CHUNK]
            st = jnp.stack([replay.shared['obs'][idx[i]] for i in range(S)])
            keys = jnp.stack([jnp.stack([
                _folded_key(14, (int(s), c0 + j))
                for j in range(idx.shape[1])]) for s in seeds])
            for k, v in fn(nov, stacked['qc'], stacked['wm'], st, keys,
                           d0).items():
                tot[k] = tot.get(k, 0.0) + np.asarray(v, np.float64).sum(1)
        tot = {k: v / CAL_STATES for k, v in tot.items()}
        ratio = (tot['sd_near'] / tot['sd_full']).astype(np.float32)
        assert np.isfinite(ratio).all() and (ratio > 0).all(), tot
        nov_cal['ratio'] = jnp.asarray(ratio)
        tot['ratio'] = ratio
        print(f'novelty lookahead {nov_horizon} steps (discount per chunk '
              f'{nov_discount:.4f}): '
              + '  '.join(f'{k} {v.round(4).tolist()}'
                          for k, v in tot.items()), flush=True)
        import json as _json
        p = out_dir / 'run_info.json'
        info = _json.loads(p.read_text())
        info['novelty'] = {'horizon_steps': nov_horizon,
                           'discount_per_chunk': nov_discount,
                           'pretrain_steps': steps,
                           **{k: v.tolist() for k, v in tot.items()}}
        p.write_text(_json.dumps(info, indent=2))

    # Check-only hook (log-only): dump the QC start indices of the first
    # 500 updates, for the proof that wm_online_frac never shifts them.
    _dump_starts_dir = None
    if os.environ.get('JAX_ENGINE_DUMP_QC_STARTS'):
        _dump_starts_dir = pathlib.Path(
            os.environ['JAX_ENGINE_DUMP_QC_STARTS'])
        _dump_starts_dir.mkdir(parents=True, exist_ok=True)

    cur_shard = [0]

    def use_shard_for_step(step):
        """ dataset_dir mode: make the offline region hold the file that
            training step `step` uses, (step // interval) mod num files
            (official QC main.py:167-176). No-op in single-file mode. """
        if not shards:
            return
        k = (int(step) // shard_interval) % len(shards)
        if k != cur_shard[0]:
            replay.replace_offline(jr.prepare_offline(
                load_shard(shards[k]), clip_actions=False))
            cur_shard[0] = k
            print(f'step {step}: offline data -> '
                  f'{os.path.basename(shards[k])}', flush=True)

    def train_updates(step_index, phase_key, log_step=None):
        """ One loop step's gradient work: wm every train_every, one QC.
            Every log_every steps the per-seed training metrics (critic Q,
            the losses, the TD-target mean as the world-model value) go to
            seed<k>/metrics.jsonl -- the written files the Part 5
            behaviour comparison reads. """
        nonlocal stacked, n_updates
        if arm_name == 'qc_sqc' and phase_key != 0 and not sqc_stage[0] \
                and step_index > sqc_switch:
            stacked = je.switch_to_sqc(stacked)
            sqc_stage[0] = True
            print(f'online step {step_index}: switched from QC to SQC',
                  flush=True)
        on = (log_step is not None
              and step_index % int(general.log_every) == 0)
        row = [{} for _ in seeds] if on else None
        t = config.tdmpc
        if arm_name != 'qc' and step_index % int(t.train_every) == 0:
            ring, on_starts = replay.wm_starts(int(t.batch_size),
                                               int(t.horizon), gens,
                                               wm_gens, wm_online_frac,
                                               wm_online_min_rows)
            wb = (replay.gather_windows(ring) if on_starts is None
                  else replay.gather_windows_mixed(ring, on_starts))
            keys = jnp.stack([train_step_key(2, int(s),
                                             phase_key + step_index)
                              for s in seeds])
            if diag is not None and on and phase_key != 0:
                # PRE-update params: the split decomposes the same loss
                # the update minimises (and wparts reports).
                n_on = 0 if on_starts is None else int(on_starts.shape[-1])
                diag.on_wm_batch(stacked, wb, ring, n_on, replay,
                                 int(t.horizon), log_step)
            stacked, wparts = wm_step(stacked, wb, keys)
            if on:
                for k in ('loss_total', 'loss_consistency', 'loss_reward',
                          'loss_value', 'loss_pi', 'td_target_mean'):
                    vals = np.asarray(wparts[k])
                    for i in range(S):
                        row[i][f'wm/{k}'] = float(vals[i])
                if wm_online_frac > 0.0:
                    # Gated so the 0.0 default's metrics.jsonl stays
                    # byte-identical to pre-key runs (proof P1).
                    for i in range(S):
                        row[i]['wm/online_batch_frac'] = float(
                            replay.last_wm_online_frac[i])
        cstarts = replay.starts(int(config.chunk.batch_size), chunk_len,
                                gens)
        if _dump_starts_dir is not None and n_updates < 500:
            np.save(_dump_starts_dir / f'qc_{phase_key}_{step_index}.npy',
                    cstarts)
        cb = replay.gather_chunks(cstarts, qc_cfg['gamma'])
        keys = jnp.stack([train_step_key(1, int(s),
                                         phase_key + step_index)
                          for s in seeds])
        aparts = {}
        if arm_name == 'qc_sqc' and phase_key != 0 and not sqc_stage[0]:
            stacked, aparts = actor_step(stacked, cb, jnp.stack(
                [_folded_key(15, (int(s), step_index)) for s in seeds]))
        stacked, qparts = (sqc_step if sqc_stage[0] else qc_step)(
            stacked, cb, keys)
        n_updates += 1
        if nov_discount > 0.0 and 'nov' in stacked:
            new_nov, nparts = nov_step(stacked['nov'], stacked['wm'], cb,
                                       qparts['next_chunk'], nov_cal['d0'])
            stacked = {**stacked, 'nov': new_nov}
            if on:
                for k in nparts:
                    vals = np.asarray(nparts[k])
                    for i in range(S):
                        row[i][f'novelty/{k}'] = float(vals[i])
        if on:
            import json as _json
            for k in ('critic_loss', 'actor_loss', 'bc_flow_loss',
                      'distill_loss', 'critic_q', 'critic_target_q'):
                vals = np.asarray(qparts[k])
                for i in range(S):
                    row[i][f'sac/{k}'] = float(vals[i])
            for k, v in aparts.items():
                for i in range(S):
                    row[i][f'sac/{k}'] = float(np.asarray(v)[i])
            if arm_name == 'qc_sqc':
                for i in range(S):
                    row[i]['sac/sqc_stage'] = float(sqc_stage[0])
            for i in range(S):
                row[i]['step'] = int(log_step)
                with open(metrics_files[i], 'a') as f:
                    f.write(_json.dumps(row[i]) + '\n')
            wlog({f'seed{int(seeds[i])}/{k}': v
                  for i in range(S) for k, v in row[i].items()
                  if k != 'step'}, log_step)

    def decide(states, keys, collecting):
        """ Vmapped selection for all seeds; `keys` prebuilt per seed by
            collect_decision_key / eval_decision_key. Returns
            (chunks (S, L, A), pick_changed (S,), mean_bonus (S,), aux);
            aux is the selection diagnostics dict (per-seed arrays),
            consumed only by the optional decision log. """
        emas = stacked['ema']
        gs = jnp.asarray([b.gate for b in bandits], jnp.float32)
        if collecting and beta > 0.0 and novelty_mode == 'disagreement':
            # Trap 6: no collection decision may run uncalibrated. The
            # eval path (collecting=False) never reads w.
            assert cal['w'] is not None, \
                'collection decision before calibration'
        w_arr = cal['w'] if cal['w'] is not None \
            else jnp.zeros((S,), jnp.float32)
        idx, crit_idx, take, bonus_mean, aux = (
            sqc_select_fn if sqc_stage[0] else select_fn)(
            stacked['qc'], stacked['wm'], jnp.asarray(states), keys, emas,
            gs, w_arr, collecting,
            {'critic': stacked['nov']['critic'], 'd0': nov_cal['d0'],
             'ratio': nov_cal['ratio']}
            if nov_discount > 0.0 and collecting else None)
        chunks = np.asarray(take).reshape(S, chunk_len, action_dim)
        aux = {k: np.asarray(v) for k, v in aux.items()}
        aux['idx'] = np.asarray(idx)
        aux['crit_idx'] = np.asarray(crit_idx)
        return (chunks, np.asarray(idx != crit_idx),
                np.asarray(bonus_mean), aux)

    def run_eval(step):
        eval_envs = ParallelEnvs(general, seeds)
        n_ep = int(general.eval_episodes)
        rets = np.zeros((S, n_ep))
        succ = np.zeros((S, n_ep))
        lens = np.zeros((S, n_ep))
        cohs = np.zeros((S, n_ep))
        for ep in range(n_ep):
            if os.environ.get('JAX_ENGINE_SEED_EVAL_RESETS'):
                # Check-only determinism hook (mirror_invariance): the
                # reference evaluates on UNSEEDED resets, so real runs keep
                # that; with this env var each eval episode's reset seed is
                # a fixed function of (seed, eval step, episode).
                obs = eval_envs.reset(
                    seeds=[int(s) * 100003 + step * 101 + ep
                           for s in seeds])
            else:
                obs = eval_envs.reset()
            alive = np.ones(S, bool)
            ep_ret = np.zeros(S)
            ep_suc = np.zeros(S, bool)
            ep_len = np.zeros(S, int)
            eef = [[] for _ in range(S)]
            chunks = None
            pos = chunk_len
            dcount = 0
            while alive.any():
                if coh_on:
                    for i in range(S):
                        if alive[i]:
                            # .copy(): obs[i] is a view that the in-place
                            # update below mutates; without it every stored
                            # position ends up equal to the FINAL
                            # observation and coherence reads exactly 0.
                            eef[i].append(
                                obs[i][eef_slice[0]:eef_slice[1]].copy())
                if pos >= chunk_len:
                    keys = jnp.stack([eval_decision_key(int(s), step, ep,
                                                        dcount)
                                      for s in seeds])
                    chunks, _, _, _ = decide(obs, keys, collecting=False)
                    pos = 0
                    dcount += 1
                acts = chunks[:, pos]
                pos += 1
                outs = eval_envs.step(acts, alive=alive)
                for i in range(S):
                    if not alive[i]:
                        continue
                    nobs, r, term, trunc, suc = outs[i]
                    obs[i] = nobs
                    ep_ret[i] += r
                    ep_suc[i] |= suc
                    ep_len[i] += 1
                    if term or trunc:
                        alive[i] = False
            for i in range(S):
                rets[i, ep] = ep_ret[i]
                succ[i, ep] = float(ep_suc[i])
                lens[i, ep] = ep_len[i]
                if coh_on:
                    cohs[i, ep] = temporal_coherence(np.stack(eef[i]),
                                                     stride=5)
        eval_envs.close()
        for i in range(S):
            eval_csvs[i].append(
                env_step=step, gradient_updates=n_updates,
                wall_time_s=round(time.time() - start_time, 1),
                mean_return=round(float(rets[i].mean()), 4),
                success_rate=round(float(succ[i].mean()), 4),
                coherence=(round(float(cohs[i].mean()), 6)
                           if coh_on else ''),
                mean_episode_len=round(float(lens[i].mean()), 1))
        mirror = {}
        for i in range(S):
            p = f'seed{int(seeds[i])}/eval'
            mirror[f'{p}/success_rate'] = float(succ[i].mean())
            mirror[f'{p}/mean_return'] = float(rets[i].mean())
            if coh_on:
                mirror[f'{p}/coherence'] = float(cohs[i].mean())
            mirror[f'{p}/mean_episode_len'] = float(lens[i].mean())
        mirror['eval/mean_success'] = float(succ.mean())
        mirror['eval/mean_return'] = float(rets.mean())
        wlog(mirror, step)
        print(f'step {step:7d} | per-seed success '
              f'{[round(float(s_.mean()), 2) for s_ in succ]} | '
              f'{time.time() - start_time:.0f}s', flush=True)

    use_wandb = general.wandb_mode != 'disabled'
    if use_wandb:
        import wandb
        wandb.init(project=general.wandb_project, mode=general.wandb_mode,
                   name=(general.run_name or None) and
                   f'{general.run_name}_{arm_name}')
        # The mirror plots everything against the logged env_step value, so
        # interleaved episode/eval/training logs never violate wandb's
        # monotonic internal step.
        wandb.define_metric('env_step')
        wandb.define_metric('*', step_metric='env_step')

    def wlog(d, env_step):
        """ wandb mirror: LOG-ONLY. Host-side floats that were already
            computed for the local files; no device ops, no RNG, and a
            mirror failure must never kill a 30-hour run. """
        if not use_wandb:
            return
        try:
            import wandb
            row = {k: float(v) for k, v in d.items()}
            row['env_step'] = int(env_step)
            wandb.log(row)
        except Exception as e:   # noqa: BLE001 - log-only by contract
            print(f'wandb mirror log failed (ignored): {e}', flush=True)

    def save(tag):
        extra = {'arm': arm_name, 'seeds': list(map(int, seeds)),
                 'n_updates': n_updates,
                 'gen_states': [g.bit_generator.state for g in gens]}
        if controller == 'bandit':
            # Key inserted HERE so bandit-mode pickles stay byte-identical
            # to earlier checkpoints; under 'always' there is no bandit
            # state and the key is absent.
            extra['bandits'] = [{'pulls': b.pulls, 'arm': b.arm}
                                for b in bandits]
        extra['replay_n_added'] = replay.n_added
        if arm_name == 'qc_sqc':
            extra['sqc_stage'] = sqc_stage[0]
        if wm_online_frac > 0.0:
            # Optional key: at 0.0 the dedicated WM-online generators are
            # never drawn from (their fresh init is exact on load), and
            # omitting it keeps 0.0 checkpoints byte-identical to pre-key
            # ones (proof P1).
            extra['wm_gen_states'] = [g.bit_generator.state
                                      for g in wm_gens]
        if cal['w'] is not None:
            # Every online-phase save carries the calibration; a load that
            # finds it restores it and never recalibrates (ruled option a,
            # 2026-12-16). ref_ratio runs never set it, so their
            # checkpoints stay byte-identical to 10c7f1f's.
            extra['calibration'] = {
                'w': [float(x) for x in np.asarray(cal['w'])],
                'd0': [float(x) for x in np.asarray(cal['d0'])],
                'sigma_Q0': [float(x) for x in np.asarray(cal['sigma_Q0'])],
                'n_states': int(cal['n_states'])}
        path = out_dir / f'engine_{tag}.ckpt'
        je.save_checkpoint(path, stacked, extra)
        print(f'checkpoint saved: {path}', flush=True)
        if getattr(general, 'upload_checkpoints', False) and use_wandb:
            import hashlib

            import wandb
            name = (general.run_name or out_dir.name) + '-checkpoints'
            artifact = wandb.Artifact(name, type='checkpoint')
            artifact.add_file(str(path))
            logged = wandb.log_artifact(artifact)
            logged.wait()   # upload completes or raises
            with open(path, 'rb') as f:
                local_md5 = hashlib.md5(f.read()).hexdigest()
            entry = logged.manifest.entries.get(path.name)
            remote_ok = entry is not None and entry.digest is not None
            print(f'wandb artifact upload verified: {name}:'
                  f'{logged.version} entry_present={remote_ok} '
                  f'local_md5={local_md5}', flush=True)
            if not remote_ok:
                raise SystemExit('wandb artifact upload verification '
                                 'failed')
        return path

    # control and explore_v1 share one training recipe (their offline
    # phases are identical at beta 0), so their checkpoints interchange;
    # the qc arm trains different objectives on the same net shapes, so a
    # cross-load would silently 'work'. Refuse it loudly instead.
    ARM_GROUPS = {'control': 'fql', 'explore_v1': 'fql', 'qc': 'qc',
                  'qc_wm': 'qc_wm', 'qc_explore': 'qc_wm',
                  'qc_sqc': 'qc_wm'}

    if load_ckpt is not None:
        loaded, extra = je.load_checkpoint(load_ckpt)
        ckpt_arm = extra['arm']
        if ARM_GROUPS.get(ckpt_arm) != ARM_GROUPS[arm_name]:
            raise ValueError(
                f'checkpoint {load_ckpt} was trained by arm '
                f'{ckpt_arm!r}, which --arm={arm_name} cannot load: '
                f'qc checkpoints only load into --arm=qc, qc_wm '
                f'checkpoints into qc_wm/qc_explore, and '
                f'control/explore_v1 checkpoints into those arms')
        assert extra['seeds'] == list(map(int, seeds)), \
            (extra['seeds'], seeds)
        assert extra['replay_n_added'] == 0, \
            'branching expects an OFFLINE checkpoint (no online data)'
        stacked = loaded
        n_updates = extra['n_updates']
        for g, st in zip(gens, extra['gen_states']):
            g.bit_generator.state = st
        # Older checkpoints (engine_offline.ckpt included) predate the
        # dedicated WM-online generators; they stay at their fresh init,
        # which is exact: nothing had drawn from them by any offline save
        # (n_added == 0 throughout the offline phase).
        for g, st in zip(wm_gens, extra.get('wm_gen_states', [])):
            g.bit_generator.state = st
        if controller == 'bandit':
            # A checkpoint written under 'always' has no bandit state;
            # fresh bandits are exact (branching asserts replay_n_added
            # == 0, so no episode was ever reported). Under 'always' any
            # stored bandit state is ignored.
            for b, bs in zip(bandits, extra.get('bandits', [])):
                b.pulls = list(bs['pulls'])
                b.arm = int(bs['arm'])
        if 'calibration' in extra:
            cb = extra['calibration']
            cal.update(w=jnp.asarray(cb['w'], jnp.float32),
                       d0=np.asarray(cb['d0'], np.float32),
                       sigma_Q0=np.asarray(cb['sigma_Q0'], np.float32),
                       n_states=int(cb['n_states']), restored=True)
            _log_calibration('restored from checkpoint')
        print(f'branched from {load_ckpt} at {n_updates} update steps')

    # ------------------------------------------------------------ offline
    offline_steps = int(general.num_offline_steps)
    if resume_offline:
        assert load_ckpt is not None, 'resume_offline needs --load'
        assert n_updates < offline_steps, \
            (f'checkpoint already at {n_updates} updates >= '
             f'{offline_steps} offline steps')
        start_i = n_updates + 1
        print(f'resuming the offline phase at step {start_i}')
    else:
        start_i = 1
    for i in range(start_i,
                   offline_steps + 1
                   if (load_ckpt is None or resume_offline) else 0):
        use_shard_for_step(i)
        train_updates(i, phase_key=0, log_step=i)
        if i % int(general.eval_every) == 0:
            run_eval(i)
        if general.offline_save_every \
                and i % int(general.offline_save_every) == 0:
            save('latest')
    if offline_steps > 0 and (load_ckpt is None or resume_offline):
        save('offline')
        print(f'Offline phase done: {n_updates} update steps')

    # ------------------------------------------------------------- online
    # dataset_dir mode: the online phase keeps the file in use at the last
    # offline step (official QC builds its online buffer from the last
    # loaded train_dataset, main.py:205-207); a branch run loads it here.
    use_shard_for_step(offline_steps)
    if beta > 0.0 and novelty_mode == 'disagreement' \
            and int(general.num_online_steps) > 0 and cal['w'] is None:
        # Once, after any offline phase / checkpoint load and before the
        # first collection decision; never again mid-run (a checkpoint
        # that carried a calibration block was restored above instead).
        calibrate()
    if nov_discount > 0.0 and int(general.num_online_steps) > 0:
        pretrain_novelty(int(config.wm_explore.novelty_pretrain_steps))
    if arm_name == 'qc_sqc':
        stacked = je.init_background_actor_opt(stacked)
    if diag is not None:
        if arm_name == 'explore_v1' and cal['w'] is not None:
            diag.set_w(np.asarray(cal['w']), source='explore')
        elif arm_name == 'control':
            # sqc counterfactual: w exactly as explore would calibrate it
            # (dedicated RNG streams a control run never touches).
            diag.calibrate_counterfactual(stacked)
    run_online(config, arm_name, seeds, out_dir, envs, replay, stacked,
               qc_step, wm_step, select_fn, bandits, gens, eval_csvs,
               ep_csvs, decide, run_eval, save, train_updates,
               offline_steps, chunk_len, action_dim, wlog,
               diag=diag, stacked_getter=lambda: stacked)
    if diag is not None:
        diag.close()
    envs.close()
    if replay.wm_online_windows_checked:
        print(f'wm online windows checked by the bounds assert: '
              f'{replay.wm_online_windows_checked}', flush=True)
    if use_wandb:
        import wandb
        wandb.finish()


def run_online(config, arm_name, seeds, out_dir, envs, replay, stacked,
               qc_step, wm_step, select_fn, bandits, gens, eval_csvs,
               ep_csvs, decide, run_eval, save, train_updates,
               offline_steps, chunk_len, action_dim, wlog, diag=None,
               stacked_getter=None):
    general = config.general
    S = len(seeds)
    obs = envs.reset(seeds=seeds)
    pos = np.full(S, chunk_len)
    chunks = np.zeros((S, chunk_len, action_dim), np.float32)
    ep_ret = np.zeros(S)
    ep_suc = np.zeros(S, bool)
    ep_bonus_changed = np.zeros(S)
    ep_bonus_sum = np.zeros(S)
    ep_d_sum = np.zeros(S)
    ep_decisions = np.zeros(S)
    # mean_cand_disagreement is written only for bonus-scoring runs (same
    # rule as the ep_csvs field list in run()).
    beta_rt = float(config.wm_explore.beta) if arm_name in EXPLORE_ARMS \
        else 0.0
    # 10k per the brief; the env var is a CHECK-ONLY override so smoke
    # runs can exercise the probe path.
    jdg_probe_every = int(os.environ.get('JAX_ENGINE_DIAG_PROBE_EVERY',
                                         10_000))
    for b in bandits:
        b.begin_episode()

    # Optional per-decision log (JAX_ENGINE_DECISION_LOG=1): one CSV per
    # seed under <out_dir>/seed<k>/decision_log.csv, one row per APPLIED
    # collection decision. Log-only: nothing reads it back, and with the
    # env var unset no file is touched.
    dlog_files = None
    if os.environ.get('JAX_ENGINE_DECISION_LOG') == '1':
        dlog_fields = ['step', 'decision', 'idx', 'crit_idx',
                       'pick_changed', 'bonus_mean', 'sigma_q', 'd_mean',
                       'd_ref', 'ratio_mean', 'nu_mean', 'nu_max',
                       'nu_frac_active', 'nu_frac_saturated', 'bandit_arm']
        dlog_files = [pathlib.Path(out_dir)
                      / f'seed{int(s)}' / 'decision_log.csv'
                      for s in seeds]
        for p in dlog_files:
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.exists():
                with open(p, 'w') as f:
                    f.write(','.join(dlog_fields) + '\n')

    global_step = 0
    decision_counter = 0
    while global_step < int(general.num_online_steps):
        if (pos >= chunk_len).any():
            keys = jnp.stack([collect_decision_key(int(s),
                                                   decision_counter)
                              for s in seeds])
            fresh, changed, bonus_mean, aux = decide(obs, keys,
                                                     collecting=True)
            decision_counter += 1
            if diag is not None:
                diag.on_decision(stacked_getter(), obs, keys, aux,
                                 [pos[i] >= chunk_len for i in range(S)],
                                 offline_steps + global_step,
                                 decision_counter - 1)
            for i in range(S):
                if pos[i] >= chunk_len:
                    chunks[i] = fresh[i]
                    pos[i] = 0
                    ep_bonus_changed[i] += float(changed[i])
                    ep_bonus_sum[i] += float(bonus_mean[i])
                    ep_d_sum[i] += float(aux['d_mean'][i])
                    ep_decisions[i] += 1
                    if dlog_files is not None:
                        with open(dlog_files[i], 'a') as f:
                            f.write(','.join(str(x) for x in (
                                global_step, decision_counter - 1,
                                int(aux['idx'][i]),
                                int(aux['crit_idx'][i]),
                                int(aux['idx'][i] != aux['crit_idx'][i]),
                                float(bonus_mean[i]),
                                float(aux['sigma_q'][i]),
                                float(aux['d_mean'][i]),
                                float(aux['d_ref'][i]),
                                float(aux['ratio_mean'][i]),
                                float(aux['nu_mean'][i]),
                                float(aux['nu_max'][i]),
                                float(aux['nu_frac_active'][i]),
                                float(aux['nu_frac_saturated'][i]),
                                int(bandits[i].gate))) + '\n')
        acts = np.stack([chunks[i, pos[i]] for i in range(S)])
        pos += 1
        outs = envs.step(acts)
        rewards = np.asarray([o[1] for o in outs], np.float32)
        terms = np.asarray([o[2] for o in outs])
        truncs = np.asarray([o[3] for o in outs])
        next_obs = np.stack([o[0] for o in outs])
        replay.add_batch(obs, acts, rewards, next_obs, terms, truncs)
        ep_ret += rewards
        ep_suc |= np.asarray([o[4] for o in outs])
        done = terms | truncs
        if diag is not None:
            diag.on_step(stacked_getter(), obs, acts, next_obs, terms,
                         truncs, None, offline_steps + global_step + 1)
        if done.any():
            idxs = [i for i in range(S) if done[i]]
            for i in idxs:
                bandits[i].report_episode_return(float(ep_ret[i]))
                extra_cols = {}
                if beta_rt > 0.0:
                    extra_cols['mean_cand_disagreement'] = round(
                        float(ep_d_sum[i] / max(ep_decisions[i], 1)), 9)
                ep_csvs[i].append(
                    end_step=global_step + 1,
                    **{'return': round(float(ep_ret[i]), 4)},
                    success_ever=int(ep_suc[i]),
                    beta_active=round(bandits[i].gate, 1),
                    mean_bonus=round(
                        float(ep_bonus_sum[i] / max(ep_decisions[i], 1)),
                        6),
                    frac_bonus_changed_pick=round(
                        float(ep_bonus_changed[i]
                              / max(ep_decisions[i], 1)), 4),
                    **extra_cols)
                if diag is not None:
                    diag.on_episode_end(i, global_step + 1,
                                        float(ep_ret[i]),
                                        bool(ep_suc[i]))
                p = f'seed{int(seeds[i])}/episode'
                wlog({f'{p}/return': float(ep_ret[i]),
                      f'{p}/success_ever': float(ep_suc[i]),
                      f'{p}/beta_active': bandits[i].gate,
                      f'{p}/mean_bonus': float(
                          ep_bonus_sum[i] / max(ep_decisions[i], 1)),
                      f'{p}/frac_bonus_changed_pick': float(
                          ep_bonus_changed[i] / max(ep_decisions[i], 1))},
                     offline_steps + global_step + 1)
                ep_ret[i] = 0.0
                ep_suc[i] = False
                ep_bonus_changed[i] = 0.0
                ep_bonus_sum[i] = 0.0
                ep_d_sum[i] = 0.0
                ep_decisions[i] = 0
                bandits[i].begin_episode()
                pos[i] = chunk_len
            resets = envs.reset_some(idxs)
            for i, o in resets.items():
                next_obs[i] = o
        obs = next_obs

        global_step += 1
        if diag is not None and global_step % jdg_probe_every == 0:
            diag.on_probe(stacked_getter(), offline_steps + global_step)
        if global_step >= int(general.start_training):
            train_updates(global_step, phase_key=50_000_000,
                          log_step=offline_steps + global_step)
        if global_step % int(general.eval_every) == 0:
            run_eval(offline_steps + global_step)
        if global_step % int(general.save_every) == 0:
            save('latest')
    save('final')
    print('Finish training', flush=True)

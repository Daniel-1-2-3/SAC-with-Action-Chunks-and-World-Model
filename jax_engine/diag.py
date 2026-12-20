""" Bonus diagnostics for the robomimic comparison (the robomimic brief's
    Part 4). LOG-ONLY by construction:

      - every quantity is recomputed in SEPARATE jitted functions from the
        same inputs (params, states, the decision's own jax key) the real
        decision path used -- the path's compiled programs are untouched,
        so runs with diagnostics on and off are bitwise identical
        (proof: the brief's logging on/off check);
      - the only numpy RNGs touched are DEDICATED ones: the counterfactual
        calibration reuses explore's own dedicated constants
        (default_rng(2_000_000_033 + seed), fold_in base 11), which an
        sqc run never draws from; the fixed probe set uses
        default_rng(3_000_000_017 + seed), used nowhere else;
      - outputs go to each seed's <out_dir>/seed<k>/diag/ directory and
        NEVER into metrics.jsonl / episodes.csv / checkpoints, so those
        stay bitwise identical with diagnostics on.

    Because the diagnostic recompute is a different XLA program than the
    decision path, its copies of in-path values (candidate scores, d) can
    differ from the path's at float32 rounding; the pick indices
    themselves are taken from the path's real outputs.

    Files per seed:
      diag/decisions_<n>.npz   one row per APPLIED collection decision:
          step, decision, idx, crit_idx, changed, rank, value_given_up,
          sigma_q, d_mean/d_std/d_min/d_max, bonus_std, ratio, w,
          exec_pred_error, exec_d (NaN when the chunk was cut short by an
          episode end), stage signals at chunk end (4), and the full
          16-vectors critic_scores, d, bonus.
      diag/episodes.csv        per episode: success, raw return,
          decisions, frac_changed, mean_bonus_over_sigma, stage maxes.
      diag/probe.jsonl         every 10k online steps: mean d and mean
          latent prediction error on the fixed offline window set and the
          rolling recent-online window set (2048 each).
      diag/wm_split.jsonl      the WM consistency and reward losses split
          into the online and offline halves of each logged batch.
      diag/calibration.json    the w used (explore: the arm's own w;
          sqc: the counterfactual w computed exactly as explore would).
"""

import json
import pathlib
from collections import deque

import numpy as np

import jax
import jax.numpy as jnp

from jax_engine import nets as jn
from jax_engine import select as js
from jax_engine import wm as jwm

PROBE_EVERY = 10_000
PROBE_SET = 2048
CAL_STATES = 4096
CAL_CHUNK = 256


def _exec_one(wm_p, obs0, actions, next_obs):
    """ For one executed chunk: the WM's latent prediction error against
        the real next states (the consistency-loss measure: ensemble-mean
        rollout, per-step MSE to encode(real), mean over steps) next to
        its path disagreement d for the same chunk. actions (H, A),
        next_obs (H, obs). """
    z = jn.encode(wm_p, obs0.reshape(1, -1))
    err = 0.0
    for t in range(actions.shape[0]):
        preds = jn.next_all(wm_p, z, actions[t].reshape(1, -1))
        z = preds.mean(0)
        real_z = jn.encode(wm_p, next_obs[t].reshape(1, -1))
        err = err + ((z - real_z) ** 2).mean()
    err = err / actions.shape[0]
    d = jwm.path_disagreement(wm_p, jn.encode(wm_p, obs0.reshape(1, -1)),
                              actions.reshape(1, *actions.shape))[0]
    return err, d


def _wm_split_rows(wm_p, batch, cfg_bits):
    """ Per-row consistency and reward losses, the exact decomposition of
        jwm.losses' batch means (same rho discounting, same /horizon, no
        dropout enters either term). Returns ((B,), (B,)). """
    gamma_unused = None  # noqa: F841 (parity with losses' signature docs)
    obs0 = batch['obs'][:, 0]
    horizon = batch['action'].shape[1]
    z = jn.encode(wm_p, obs0)
    next_z_real = jn.encode(wm_p, batch['next_obs'])
    cons = 0.0
    rew = 0.0
    rho = 1.0
    for t in range(horizon):
        w = batch['valid'][:, t]
        rew = rew + rho * (w * jn.soft_ce(
            jn.reward_logits(wm_p, z, batch['action'][:, t]),
            batch['reward'][:, t], cfg_bits['vmin'], cfg_bits['vmax'],
            cfg_bits['num_bins'])).squeeze(-1)
        preds = jn.next_all(wm_p, z, batch['action'][:, t])
        # per-row: mean over latent dims AND the dynamics ensemble axis
        # (losses' batch .mean() covers both; this is its exact per-row
        # decomposition)
        cons = cons + rho * (
            w.squeeze(-1) * ((preds - next_z_real[:, t]) ** 2)
            .mean(-1).mean(0))
        z = preds.mean(0)
        rho *= cfg_bits['rho']
    return cons / horizon, rew / horizon


class BonusDiag:
    """ All hooks are no-ops unless constructed; run.py constructs one only
        when JAX_ENGINE_BONUS_DIAG is set for a control/explore_v1 run. """

    def __init__(self, out_dir, seeds, qc_cfg, wm_cfg, chunk_len,
                 action_dim, select_n, beta, offline, calib_key_fn,
                 w_getter, shard_size=20_000):
        self.seeds = [int(s) for s in seeds]
        self.S = len(self.seeds)
        self.chunk_len = int(chunk_len)
        self.action_dim = int(action_dim)
        self.n = int(select_n)
        self.beta = float(beta)
        self.offline = offline
        self.calib_key_fn = calib_key_fn
        self.w_getter = w_getter
        self.shard_size = int(shard_size)
        self.q_agg = qc_cfg['q_agg']
        self.cfg_bits = {k: wm_cfg[k] for k in ('vmin', 'vmax', 'num_bins',
                                                'rho')}
        self.dirs = []
        for s in self.seeds:
            d = pathlib.Path(out_dir) / f'seed{s}' / 'diag'
            d.mkdir(parents=True, exist_ok=True)
            self.dirs.append(d)
        chunk_dim = self.action_dim * self.chunk_len
        n = self.n

        def cand_one(qc_p, wm_p, state, key, w):
            cand_noise = jax.random.normal(key, (n, chunk_dim))
            cands, qs, cs = js.score_candidates(qc_p, state, cand_noise,
                                                self.q_agg)
            feat_n = jnp.broadcast_to(state.reshape(1, -1),
                                      (n, state.shape[-1]))
            acts = cands.reshape(n, self.chunk_len, self.action_dim)
            d = jwm.path_disagreement(wm_p, jn.encode(wm_p, feat_n), acts)
            return cs, d, w * d

        self._cand = jax.jit(jax.vmap(cand_one,
                                      in_axes=(0, 0, 0, 0, 0)))
        self._exec = jax.jit(_exec_one)
        self._exec_batch = jax.jit(jax.vmap(_exec_one,
                                            in_axes=(None, 0, 0, 0)))
        self._split = jax.jit(jax.vmap(
            lambda p, b: _wm_split_rows(p, b, self.cfg_bits)))

        def cal_one(qc_p, wm_p, state, key):
            cs, d, _ = cand_one(qc_p, wm_p, state, key,
                                jnp.zeros((), jnp.float32))
            return d.mean(), cs.std()

        self._cal = jax.jit(jax.vmap(jax.vmap(
            cal_one, in_axes=(None, None, 0, 0)), in_axes=(0, 0, 0, 0)))

        # Fixed offline probe windows: starts whose 5-step window stays
        # inside one episode, sampled once from a DEDICATED rng.
        term = np.asarray(offline['terminal']).reshape(-1)
        H = self.chunk_len
        ok = np.ones(len(term) - H, bool)
        for t in range(H - 1):
            ok &= term[t:len(term) - H + t] < 0.5
        valid_starts = np.nonzero(ok)[0]
        self.probe_starts = [
            np.random.default_rng(3_000_000_017 + s).choice(
                valid_starts, PROBE_SET, replace=True)
            for s in self.seeds]

        # Rolling recent-online window buffers (host-side copies of the
        # collected transitions; reads nothing back).
        self.recent = [deque(maxlen=PROBE_SET + 4 * H)
                       for _ in self.seeds]

        # Per-seed decision buffers and in-flight chunk state.
        self.rows = [[] for _ in self.seeds]
        self.shard_idx = [0] * self.S
        self.pending = [None] * self.S            # in-flight chunk window
        self.ep = [dict(dec=0, changed=0, bonus=0.0, sigma=0.0,
                        stage_max=np.zeros(4)) for _ in self.seeds]
        self.w_used = np.zeros(self.S, np.float32)

    # ---------------------------------------------------------- lifecycle

    def calibrate_counterfactual(self, stacked):
        """ sqc only: w exactly as explore would compute it (same maths,
            same dedicated RNG constants as run.calibrate; those streams
            are never drawn from by a control run). """
        rngs = [np.random.default_rng(2_000_000_033 + s)
                for s in self.seeds]
        n_rows = int(np.asarray(self.offline['obs']).shape[0])
        rows = np.stack([r.integers(0, n_rows, CAL_STATES) for r in rngs])
        d_sum = np.zeros(self.S, np.float64)
        s_sum = np.zeros(self.S, np.float64)
        used = 0
        obs = np.asarray(self.offline['obs'])
        for c0 in range(0, CAL_STATES, CAL_CHUNK):
            idx = rows[:, c0:c0 + CAL_CHUNK]
            states = jnp.stack([obs[idx[i]] for i in range(self.S)])
            keys = jnp.stack([
                jnp.stack([self.calib_key_fn(int(s), c0 + j)
                           for j in range(idx.shape[1])])
                for s in self.seeds])
            d_c, s_c = self._cal(stacked['qc'], stacked['wm'], states,
                                 keys)
            d_sum += np.asarray(d_c, np.float64).sum(axis=1)
            s_sum += np.asarray(s_c, np.float64).sum(axis=1)
            used += idx.shape[1]
        d0 = d_sum / used
        sigma = s_sum / used
        w = (self.beta * sigma / np.maximum(d0, 1e-30)).astype(np.float32)
        self.set_w(w, source='counterfactual', d0=d0, sigma_Q0=sigma)

    def set_w(self, w, source, d0=None, sigma_Q0=None):
        self.w_used = np.asarray(w, np.float32).reshape(self.S)
        for i, d in enumerate(self.dirs):
            with open(d / 'calibration.json', 'w') as f:
                json.dump({'w': float(self.w_used[i]), 'source': source,
                           'd0': None if d0 is None else float(d0[i]),
                           'sigma_Q0': (None if sigma_Q0 is None
                                        else float(sigma_Q0[i]))}, f,
                          indent=2)

    # ------------------------------------------------------------- hooks

    def on_decision(self, stacked, states, keys, aux, applied, step,
                    decision):
        cs, d, bonus = self._cand(stacked['qc'], stacked['wm'],
                                  jnp.asarray(states), keys,
                                  jnp.asarray(self.w_used))
        cs = np.asarray(cs, np.float64)
        d = np.asarray(d, np.float64)
        bonus = np.asarray(bonus, np.float64)
        for i in range(self.S):
            if not applied[i]:
                continue
            idx = int(aux['idx'][i])
            crit = int(aux['crit_idx'][i])
            order = np.argsort(-cs[i], kind='stable')
            rank = int(np.nonzero(order == idx)[0][0])
            sigma = float(cs[i].std())
            row = dict(step=step, decision=decision, idx=idx,
                       crit_idx=crit, changed=int(idx != crit),
                       rank=rank,
                       value_given_up=float(cs[i][crit] - cs[i][idx]),
                       sigma_q=sigma, d_mean=float(d[i].mean()),
                       d_std=float(d[i].std()), d_min=float(d[i].min()),
                       d_max=float(d[i].max()),
                       bonus_std=float(bonus[i].std()),
                       ratio=float(bonus[i].std() / max(sigma, 1e-30)),
                       w=float(self.w_used[i]),
                       exec_pred_error=np.nan, exec_d=np.nan,
                       stage=np.full(4, np.nan),
                       critic_scores=cs[i].astype(np.float32),
                       d_vec=d[i].astype(np.float32),
                       bonus_vec=bonus[i].astype(np.float32))
            self.rows[i].append(row)
            # a fresh chunk starts for this seed
            self.pending[i] = dict(row=row, obs0=np.array(states[i]),
                                   acts=[], nobs=[])
            e = self.ep[i]
            e['dec'] += 1
            e['changed'] += int(idx != crit)
            e['bonus'] += float(bonus[i].mean())
            e['sigma'] += sigma

    def on_step(self, stacked, obs, acts, next_obs, terms, truncs, stages,
                step):
        H = self.chunk_len
        for i in range(self.S):
            # rolling online probe windows
            self.recent[i].append((obs[i].copy(), acts[i].copy(),
                                   next_obs[i].copy(),
                                   bool(terms[i] or truncs[i])))
            p = self.pending[i]
            if p is not None:
                p['acts'].append(acts[i].copy())
                p['nobs'].append(next_obs[i].copy())
                done = bool(terms[i] or truncs[i])
                if len(p['acts']) == H or done:
                    if stages is not None:
                        p['row']['stage'] = np.asarray(stages[i],
                                                       np.float64)
                        self.ep[i]['stage_max'] = np.maximum(
                            self.ep[i]['stage_max'],
                            np.asarray(stages[i], np.float64))
                    if len(p['acts']) == H:
                        wm_i = jax.tree.map(lambda x: x[i], stacked['wm'])
                        err, dd = self._exec(
                            wm_i, jnp.asarray(p['obs0']),
                            jnp.asarray(np.stack(p['acts'])),
                            jnp.asarray(np.stack(p['nobs'])))
                        p['row']['exec_pred_error'] = float(err)
                        p['row']['exec_d'] = float(dd)
                    self.pending[i] = None
            if len(self.rows[i]) >= self.shard_size:
                self._flush(i)

    def on_episode_end(self, i, step, ep_ret, ep_suc):
        e = self.ep[i]
        dec = max(e['dec'], 1)
        with open(self.dirs[i] / 'episodes.csv', 'a') as f:
            if f.tell() == 0:
                f.write('end_step,return,success,decisions,frac_changed,'
                        'mean_bonus_over_sigma,stage0,stage1,stage2,'
                        'stage3\n')
            mb = e['bonus'] / dec
            ms = e['sigma'] / dec
            f.write(f"{step},{ep_ret},{int(ep_suc)},{e['dec']},"
                    f"{e['changed'] / dec:.4f},"
                    f"{mb / max(ms, 1e-30):.6g},"
                    + ','.join(str(x) for x in e['stage_max']) + '\n')
        self.ep[i] = dict(dec=0, changed=0, bonus=0.0, sigma=0.0,
                          stage_max=np.zeros(4))
        self.pending[i] = None   # a chunk cut by the episode end stays NaN

    def on_probe(self, stacked, step):
        H = self.chunk_len
        obs = np.asarray(self.offline['obs'])
        act = np.asarray(self.offline['action'])
        nobs = np.asarray(self.offline['next_obs'])
        for i in range(self.S):
            wm_i = jax.tree.map(lambda x: x[i], stacked['wm'])
            st = self.probe_starts[i]
            o0 = obs[st]
            a = np.stack([act[st + t] for t in range(H)], axis=1)
            nx = np.stack([nobs[st + t] for t in range(H)], axis=1)
            errs, ds = self._exec_batch(wm_i, jnp.asarray(o0),
                                        jnp.asarray(a), jnp.asarray(nx))
            row = {'step': step,
                   'offline_pred_error': float(np.mean(errs)),
                   'offline_d': float(np.mean(ds))}
            # recent-online windows: consecutive 5-step runs with no
            # episode boundary inside
            buf = list(self.recent[i])
            wins = []
            for s0 in range(len(buf) - H, -1, -1):
                if any(buf[s0 + t][3] for t in range(H - 1)):
                    continue
                wins.append(s0)
                if len(wins) >= PROBE_SET:
                    break
            if wins:
                o0 = np.stack([buf[s][0] for s in wins])
                a = np.stack([[buf[s + t][1] for t in range(H)]
                              for s in wins])
                nx = np.stack([[buf[s + t][2] for t in range(H)]
                               for s in wins])
                errs, ds = self._exec_batch(wm_i, jnp.asarray(o0),
                                            jnp.asarray(a),
                                            jnp.asarray(nx))
                row['online_pred_error'] = float(np.mean(errs))
                row['online_d'] = float(np.mean(ds))
                row['online_windows'] = len(wins)
            with open(self.dirs[i] / 'probe.jsonl', 'a') as f:
                f.write(json.dumps(row) + '\n')

    def on_wm_batch(self, stacked, wb, ring_starts, n_on, replay, span,
                    step):
        """ Split the batch's consistency/reward losses by each row's
            ACTUAL origin. Rows [0, n_on) are the forced-online windows.
            The remaining rows are RING windows over the whole buffer: a
            ring window is offline iff its whole address range lies inside
            the offline rows AND none of its slots has been overwritten by
            the online ring (the same overwrite test replay's
            last_wm_online_frac uses); every other ring window counts as
            ring-online (overwritten slots and windows straddling the
            offline/online boundary included). """
        cons, rew = self._split(stacked['wm'], wb)
        cons = np.asarray(cons, np.float64)
        rew = np.asarray(rew, np.float64)
        ring = np.asarray(ring_starts)
        idx0 = replay.offline_size % replay.capacity
        win = ring[..., None] + np.arange(span)
        overwritten = (np.mod(win - idx0, replay.capacity)
                       < replay.n_added).any(-1)
        ring_off = ((ring + span) <= replay.offline_size) & ~overwritten

        def m(x, mask):
            return float(x[mask].mean()) if mask.any() else None

        for i in range(self.S):
            off_m = ring_off[i]
            row = {'step': step, 'n_forced_online': int(n_on),
                   'n_ring_offline': int(off_m.sum()),
                   'n_ring_online': int((~off_m).sum()),
                   'cons_forced_online': (float(cons[i, :n_on].mean())
                                          if n_on else None),
                   'cons_ring_offline': m(cons[i, n_on:], off_m),
                   'cons_ring_online': m(cons[i, n_on:], ~off_m),
                   'rew_forced_online': (float(rew[i, :n_on].mean())
                                         if n_on else None),
                   'rew_ring_offline': m(rew[i, n_on:], off_m),
                   'rew_ring_online': m(rew[i, n_on:], ~off_m)}
            with open(self.dirs[i] / 'wm_split.jsonl', 'a') as f:
                f.write(json.dumps(row) + '\n')

    # ------------------------------------------------------------ output

    def _flush(self, i):
        if not self.rows[i]:
            return
        rows = self.rows[i]
        scalars = ('step', 'decision', 'idx', 'crit_idx', 'changed',
                   'rank', 'value_given_up', 'sigma_q', 'd_mean', 'd_std',
                   'd_min', 'd_max', 'bonus_std', 'ratio', 'w',
                   'exec_pred_error', 'exec_d')
        out = {k: np.asarray([r[k] for r in rows]) for k in scalars}
        out['stage'] = np.stack([r['stage'] for r in rows])
        out['critic_scores'] = np.stack([r['critic_scores'] for r in rows])
        out['d_vec'] = np.stack([r['d_vec'] for r in rows])
        out['bonus_vec'] = np.stack([r['bonus_vec'] for r in rows])
        np.savez_compressed(
            self.dirs[i] / f'decisions_{self.shard_idx[i]:05d}.npz', **out)
        self.shard_idx[i] += 1
        self.rows[i] = []

    def close(self):
        for i in range(self.S):
            self._flush(i)

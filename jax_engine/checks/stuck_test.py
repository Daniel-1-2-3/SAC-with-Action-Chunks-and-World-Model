""" Why a trained SQC policy stops short of a full solve on a cube task, and
    what gets it moving again. Reads checkpoints only; trains nothing.

    Every variant plays the same policy from the same starts with the same
    candidate noise. They differ only while the robot is stuck: no new best
    number of cubes in place for STUCK steps, until a new best is reached.

        normal      SQC as trained: best of 16 actor chunks by the critic
        flow_random one flow-policy chunk, no critic
        flow        actor's 16 + 16 flow-policy chunks, best by the critic
        novel       actor's 16, critic + w * world-model disagreement
        flow_novel  all 32, critic + w * disagreement
        protect     flow_novel without the chunks after which the world model
                    predicts fewer cubes in place than now

    OFFLINE=<engine_offline.ckpt> in the environment plays these instead: does
    the flow policy from BEFORE online training get the robot moving again?
        normal          as above
        offline_random  when stuck, one chunk of the offline flow policy
        offline_flow    when stuck, actor's 16 + 16 of the offline flow
                        policy, best by the trained critic

    OFFLINE=<engine_offline.ckpt> BURST=1 plays these: is the robot trapped in
    a spot it can leave with a short push, after which SQC carries on?
        normal          as above
        lift            when stuck, 10 steps straight up, then SQC for 140
        burst_random    when stuck, 50 steps of the offline flow policy, then
                        SQC for 100
        burst_novel     the same 50 steps, but each chunk is the one of 16
                        the world model disagrees on most (no critic)
    The push repeats every 150 steps until a new best is reached.

    EXPLORER=1, with a --arm=frontier checkpoint (engine_latest.ckpt works
    while it trains), plays these, and splits the result by the cubes in
    place when the robot got stuck:
        normal          SQC keeps control
        random_wide     when stuck, one random chunk of the explorer's 32
        explorer        when stuck, the explorer's own pick
    It also follows the explorer's own score while the robot is stuck. If the
    score climbs while no cube is placed, its critic overrates the places it
    drives the robot to.

    w is the explore run's own calibrated weight, so one checkpoint in the list
    must be an explore run branched from the same offline phase.

    Usage: python -m jax_engine.checks.stuck_test ENV EPISODES OUT_CSV CKPT... """

import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import csv
import pathlib
import sys
import time
import zlib

from jax_engine.checks.bonus_cost import free_gb

STUCK = 200
OFFLINE = os.environ.get('OFFLINE')
BURST = os.environ.get('BURST') == '1'
PUSH = {'lift': 10, 'burst_random': 50, 'burst_novel': 50}   # steps
CYCLE = 150
EXPLORER = os.environ.get('EXPLORER') == '1'
VARIANTS = (('normal', 'random_wide', 'explorer') if EXPLORER else
            ('normal', 'lift', 'burst_random', 'burst_novel') if BURST else
            ('normal', 'offline_random', 'offline_flow') if OFFLINE else
            ('normal', 'flow_random', 'flow', 'novel', 'flow_novel',
             'protect'))
CUBE0, CUBE_DIM = 19, 9          # cube i's xyz: obs[19 + 9i : 22 + 9i]


def cube_xyz(obs, n):
    import numpy as np
    return np.stack([obs[CUBE0 + CUBE_DIM * i:CUBE0 + CUBE_DIM * i + 3]
                     for i in range(n)]) / 10.0 + np.array([0.425, 0.0, 0.0])


def why_not_placed(xyz, goals):
    """ One label per cube that is not in place. """
    import numpy as np
    out = []
    for i, (p, g) in enumerate(zip(xyz, goals)):
        d = np.linalg.norm(p - g)
        if d <= 0.04:
            continue
        others = np.delete(xyz, i, 0)
        if p[2] < 0.0 or not (0.25 <= p[0] <= 0.6 and abs(p[1]) <= 0.35):
            out.append('out of reach')
        elif d <= 0.08:
            out.append('just missed its spot')
        elif (np.linalg.norm(others - g, axis=1) < 0.05).any():
            out.append('spot taken by another cube')
        else:
            out.append('spot free, cube elsewhere')
    return out


def make_score_fn(qc_cfg, wm_cfg, n):
    """ Per seed: 3n chunks (n actor, n flow, n flow of the policy in off_flow)
        with their critic score, world-model disagreement and predicted reward
        after the last action. """
    import jax
    import jax.numpy as jnp

    from jax_engine import frontier as jfr
    from jax_engine import nets as jn
    from jax_engine import select as js
    from jax_engine import wm as jwm
    L, A = qc_cfg['chunk_len'], qc_cfg['action_dim']
    bins = jnp.linspace(wm_cfg['vmin'], wm_cfg['vmax'], wm_cfg['num_bins'])

    def one(qc, wm, off_flow, explorer, state, key):
        actor, _, qa = js.score_candidates(
            qc, state, jax.random.normal(key, (n, L * A)), qc_cfg['q_agg'])
        flow, _, qf = js.score_candidates_bc(
            qc, state, jax.random.normal(jax.random.fold_in(key, 1),
                                         (n, L * A)),
            qc_cfg['q_agg'], qc_cfg['flow_steps'])
        off, _, qo = js.score_candidates_bc(
            {**qc, 'actor_bc_flow': off_flow}, state,
            jax.random.normal(jax.random.fold_in(key, 1), (n, L * A)),
            qc_cfg['q_agg'], qc_cfg['flow_steps'])
        cands = jnp.concatenate([actor, flow, off])
        acts = cands.reshape(3 * n, L, A)
        z0 = jn.encode(wm, jnp.broadcast_to(state, (3 * n, state.shape[-1])))
        z = z0
        for k in range(L - 1):
            z = jn.next_all(wm, z, acts[:, k]).mean(0)
        r = jn.from_two_hot(jn.reward_logits(wm, z, acts[:, -1]), bins)
        if EXPLORER:
            # the explorer's score in the slot of the disagreement
            return (cands, jnp.concatenate([qa, qf, qo]), jfr.values(
                explorer, state[None], cands[None])[0], r.squeeze(-1))
        return (cands, jnp.concatenate([qa, qf, qo]),
                jwm.path_disagreement(wm, z0, acts), r.squeeze(-1))

    return jax.jit(jax.vmap(one))


def choose(variant, stuck, q, d, r_pred, r_now, w, n):
    """ The index of the chunk one robot plays. For the push variants `stuck`
        means inside a push. """
    import numpy as np
    if not stuck or variant == 'normal':
        return int(np.argmax(q[:n]))
    if variant == 'flow_random':
        return n
    if variant in ('random_wide', 'explorer'):
        pool = np.r_[:n, 2 * n:3 * n]
        return int(pool[np.argmax(d[pool])] if variant == 'explorer'
                   else pool[np.random.default_rng(
                       zlib.crc32(q.tobytes())).integers(2 * n)])
    if variant == 'burst_novel':
        return 2 * n + int(np.argmax(d[2 * n:]))
    if variant in ('offline_random', 'burst_random'):
        return 2 * n
    if variant == 'offline_flow':
        pool = np.r_[:n, 2 * n:3 * n]
        return int(pool[np.argmax(q[pool])])
    m = n if variant == 'novel' else 2 * n
    s = q[:m] + (0.0 if variant == 'flow' else w * d[:m])
    if variant == 'protect':
        ok = r_pred[:m] > r_now - 0.5
        if ok.any():
            s = np.where(ok, s, -np.inf)
    return int(np.argmax(s))


def main(env_name, episodes, out_csv, paths):
    import numpy as np
    import ogbench

    from jax_engine import engine as je
    from jax_engine import run as jrun
    from jax_engine.config import load_config

    root = pathlib.Path(__file__).resolve().parents[2]
    config = load_config(root, [f'--general.env_name={env_name}'])
    names = [pathlib.Path(p).parent.name for p in paths]
    loaded = [je.load_checkpoint(p) for p in paths]
    seeds = loaded[0][1]['seeds']
    assert all(x['seeds'] == seeds for _, x in loaded)
    assert not any(x['arm'] in jrun.QC_ARMS for _, x in loaded), 'SQC only'
    w = next((x['calibration']['w'] for _, x in loaded
              if 'calibration' in x), None)
    if EXPLORER:
        assert all('frontier' in st for st, _ in loaded), \
            'EXPLORER needs --arm=frontier checkpoints'
        w = [0.0] * len(seeds)
    assert w is not None, 'one checkpoint must be an explore run'
    S = len(seeds)
    off = None
    assert OFFLINE or not BURST, 'BURST needs OFFLINE'
    if OFFLINE:
        off, x = je.load_checkpoint(OFFLINE)
        assert x['seeds'] == seeds and x['replay_n_added'] == 0, \
            'OFFLINE must be the offline checkpoint of the same seeds'
        off = off['qc']['actor_bc_flow']
    env = ogbench.make_env_and_datasets(env_name, env_only=True)
    env.reset()
    goals = np.asarray(env.unwrapped.cur_task_info['goal_xyzs'])
    env.close()
    N = len(goals)

    free = free_gb()
    group = int(min(len(VARIANTS), (free - 7) // (0.75 * S)))
    print(f'free RAM {free:.0f} GB, playing {group} variants at a time')
    if group < 1:
        raise SystemExit('too little free RAM: not starting, it could crash '
                         'training runs on this pod')
    L = int(config.chunk.chunk_len)
    n = int(config.chunk.select_n)
    rows, reasons, t0 = [], {}, time.time()
    for name, (st, _) in zip(names, loaded):
        for g0 in range(0, len(VARIANTS), group):
            play(name, st, off, VARIANTS[g0:g0 + group], seeds, episodes, goals, w,
                 config, L, n, rows, reasons)
            print(f'{name}: {", ".join(VARIANTS[g0:g0 + group])} done, '
                  f'{(time.time() - t0) / 60:.0f} min', flush=True)
        report(name, [r for r in rows if r['run'] == name],
               reasons.get(name, []), N, seeds)
    with open(out_csv, 'w', newline='') as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    print('STUCK TEST DONE', out_csv)


def play(name, st, off, variants, seeds, episodes, goals, w, config, L, n, rows,
         reasons):
    import jax.numpy as jnp
    import numpy as np

    from jax_engine import run as jrun
    S, V, N = len(seeds), len(variants), len(goals)
    envs = jrun.ParallelEnvs(config.general, list(seeds) * V)
    A = envs.action_dim
    qc_cfg, wm_cfg = jrun.cfgs_from_config(config, A)
    score = make_score_fn(qc_cfg, wm_cfg, n)
    explorer = None
    if EXPLORER:
        off, explorer = st['frontier']['flow'], st['frontier']['critic']
    elif off is None:
        off = st['qc']['actor_bc_flow']
    for ep in range(episodes):
        obs = envs.reset(seeds=[900_000_000 + 100_000 * int(s) + ep
                                for s in seeds] * V)
        R = V * S
        alive = np.ones(R, bool)
        now = np.zeros(R, int)
        for i in range(R):
            now[i] = (np.linalg.norm(cube_xyz(obs[i], N) - goals, axis=1)
                      <= 0.04).sum()
        best, since = now.copy(), np.zeros(R, int)
        stat = [dict(solved=0, stuck_steps=0, stuck_spells=0, freed=0, lost=0,
                     lifts=0, mismatch=0, chunks=0, wm_drop=0, wm_drop_right=0,
                     real_drop=0, sd_actor=0.0, sd_flow=0.0, sd_off=0.0,
                     sd_actor_moving=0.0, sd_off_moving=0.0, flow_better=0,
                     stuck_picks=0, path_stuck=0.0, path_moving=0.0,
                     steps=0, pushed=0, own_first=0.0, own_last=0.0,
                     still_stuck=0, end_path=0.0, end_net=0.0,
                     **{f'{a}_at_{c}': 0 for a in ('stuck', 'freed')
                        for c in range(N)}) for _ in range(R)]
        up = np.zeros((R, N), bool)
        trail = [[] for _ in range(R)]
        was_stuck = np.zeros(R, bool)
        k = 0
        while alive.any():
            keys = jnp.stack([jrun._folded_key(17, (int(s), ep, k))
                              for s in seeds])
            k += 1
            acts = np.zeros((R, L, A), np.float32)
            pred = np.zeros(R)
            start = now.copy()
            for v, variant in enumerate(variants):
                if not alive[v * S:(v + 1) * S].any():
                    continue
                c, q, d, r = map(np.asarray, score(
                    st['qc'], st['wm'], off, explorer,
                    jnp.asarray(obs[v * S:(v + 1) * S]), keys))
                for j in range(S):
                    i = v * S + j
                    if not alive[i]:
                        continue
                    stuck = since[i] >= STUCK
                    x = stat[i]
                    if stuck:
                        if EXPLORER:
                            own = float(np.r_[d[j, :n], d[j, 2 * n:]].max())
                            if not was_stuck[i]:
                                x['own_first'] = own
                            x['own_last'] = own
                        x['stuck_spells'] += not was_stuck[i]
                        x[f'stuck_at_{best[i]}'] += not was_stuck[i]
                        x['stuck_picks'] += 1
                        x['sd_actor'] += c[j, :n].std(0).mean()
                        x['sd_flow'] += c[j, n:2 * n].std(0).mean()
                        x['sd_off'] += c[j, 2 * n:].std(0).mean()
                        x['flow_better'] += q[j, n:2 * n].max() \
                            > q[j, :n].max()
                    else:
                        x['sd_actor_moving'] += c[j, :n].std(0).mean()
                        x['sd_off_moving'] += c[j, 2 * n:].std(0).mean()
                    was_stuck[i] = stuck
                    act_stuck = stuck
                    if variant in PUSH:
                        act_stuck = stuck and \
                            (since[i] - STUCK) % CYCLE < PUSH[variant]
                        x['pushed'] += L * act_stuck
                    if variant == 'lift' and act_stuck:
                        acts[i, :, 2] = 1.0
                        pred[i] = now[i] - N
                        continue
                    a = choose(variant, act_stuck, q[j], d[j], r[j],
                               now[i] - N, w[j], n)
                    acts[i] = c[j, a].reshape(L, A)
                    pred[i] = r[j, a]
            played = alive.copy()
            for t in range(L):
                if not alive.any():
                    break
                for i, o in enumerate(envs.step(acts[:, t], alive=alive)):
                    if o is None:
                        continue
                    x = stat[i]
                    x['path_stuck' if since[i] >= STUCK else 'path_moving'] \
                        += np.linalg.norm(o[0][12:15] - obs[i][12:15]) / 10.0
                    x['steps'] += 1
                    obs[i] = o[0]
                    trail[i].append(obs[i][12:15] / 10.0)
                    xyz = cube_xyz(obs[i], N)
                    placed = int(round(o[1])) + N
                    x['mismatch'] += placed != int(
                        (np.linalg.norm(xyz - goals, axis=1) <= 0.04).sum())
                    x['lost'] += max(now[i] - placed, 0)
                    now[i] = placed
                    high = xyz[:, 2] > 0.05
                    x['lifts'] += int((high & ~up[i]).sum())
                    up[i] = high
                    x['stuck_steps'] += since[i] >= STUCK
                    if placed > best[i]:
                        x['freed'] += bool(was_stuck[i])
                        if was_stuck[i]:
                            x[f'freed_at_{best[i]}'] += 1
                        best[i], since[i], was_stuck[i] = placed, 0, False
                    else:
                        since[i] += 1
                    if o[4]:
                        x['solved'] = 1
                    if o[2] or o[3]:
                        alive[i] = False
            for i in np.flatnonzero(played):
                x = stat[i]
                x['chunks'] += 1
                says, real = pred[i] <= start[i] - N - 0.5, now[i] < start[i]
                x['wm_drop'] += says
                x['real_drop'] += real
                x['wm_drop_right'] += says and real
        for i in range(R):
            variant = variants[i // S]
            stat[i]['still_stuck'] = int(was_stuck[i])
            tr = np.array(trail[i][-100:])
            stat[i]['end_path'] = np.linalg.norm(np.diff(tr, axis=0),
                                                 axis=1).sum()
            stat[i]['end_net'] = np.linalg.norm(tr[-1] - tr[0])
            if variant == 'normal' and not stat[i]['solved']:
                reasons.setdefault(name, []).extend(
                    why_not_placed(cube_xyz(obs[i], N), goals))
            rows.append({'run': name, 'variant': variant,
                         'seed': int(seeds[i % S]), 'episode': ep,
                         'most_in_place': int(best[i]),
                         'at_end': int(now[i]), **stat[i]})
    envs.close()


def report(name, rows, reasons, N, seeds):
    import numpy as np

    def tot(rs, k):
        return float(sum(r[k] for r in rs))

    base = [r for r in rows if r['variant'] == 'normal']
    eps = len(base)
    print(f'\n===== {name}: {eps} episodes per variant, stuck = no new best '
          f'for {STUCK} steps')
    print('most cubes in place, normal: ' + '  '.join(
        f'{c}: {100 * np.mean([r["most_in_place"] == c for r in base]):.0f}%'
        for c in range(N + 1)))
    picks = max(tot(base, 'stuck_picks'), 1)
    free_picks = max(tot(base, 'chunks') - tot(base, 'stuck_picks'), 1)
    stuck = max(tot(base, 'stuck_steps'), 1)
    moving = max(tot(base, 'steps') - tot(base, 'stuck_steps'), 1)
    print(f'time stuck {tot(base, "stuck_steps") / eps:.0f} steps per episode, '
          f'cubes lifted {1000 * tot(base, "lifts") / max(tot(base, "steps"), 1):.1f} '
          f'per 1000 steps, placed cubes lost {tot(base, "lost") / eps:.2f} '
          'per episode')
    print(f'while stuck: spread of the 16 actor chunks '
          f'{tot(base, "sd_actor") / picks:.3f}, of 16 flow chunks '
          f'{tot(base, "sd_flow") / picks:.3f}; critic prefers a flow chunk '
          f'{100 * tot(base, "flow_better") / picks:.0f}% of the time')
    print(f'gripper travel per 100 steps: stuck '
          f'{1e4 * tot(base, "path_stuck") / stuck:.1f} cm, not stuck '
          f'{1e4 * tot(base, "path_moving") / moving:.1f} cm')
    if OFFLINE:
        print(f'spread of 16 chunks, trained actor / offline flow policy: '
              f'stuck {tot(base, "sd_actor") / picks:.3f} / '
              f'{tot(base, "sd_off") / picks:.3f}, not stuck '
              f'{tot(base, "sd_actor_moving") / free_picks:.3f} / '
              f'{tot(base, "sd_off_moving") / free_picks:.3f}')
    if reasons:
        print('cubes not in place at the end: ' + ', '.join(
            f'{r} {100 * reasons.count(r) / len(reasons):.0f}%'
            for r in sorted(set(reasons), key=reasons.count, reverse=True)))
    print(f'world model: predicted a lost cube {tot(rows, "wm_drop"):.0f} '
          f'times, right {tot(rows, "wm_drop_right"):.0f}; real losses '
          f'{tot(rows, "real_drop"):.0f} of {tot(rows, "chunks"):.0f} chunks')
    print(f'reward/position mismatches {tot(rows, "mismatch"):.0f}')
    print(f'{"variant":14s} {"solved":>7s} {"most":>6s} {"at end":>7s} '
          f'{"freed":>7s} {"lost":>6s}   most in place by seed')
    for v in VARIANTS:
        rs = [r for r in rows if r['variant'] == v]
        if not rs:
            continue
        print(f'{v:14s} {100 * np.mean([r["solved"] for r in rs]):6.1f}% '
              f'{np.mean([r["most_in_place"] for r in rs]):6.2f} '
              f'{np.mean([r["at_end"] for r in rs]):7.2f} '
              f'{100 * tot(rs, "freed") / max(tot(rs, "stuck_spells"), 1):6.0f}% '
              f'{tot(rs, "lost") / len(rs):6.2f}   '
              + '  '.join(f'{np.mean([r["most_in_place"] for r in rs if r["seed"] == s]):.2f}'
                          for s in seeds))
    if EXPLORER:
        print('\nepisodes that ended stuck: the explorer critic\'s best score '
              'when it got stuck and at the end, gripper path and net '
              'distance over the last 100 steps')
        for v in VARIANTS:
            rs = [r for r in rows if r['variant'] == v and r['still_stuck']]
            if rs:
                m = {k: tot(rs, k) / len(rs) for k in
                     ('own_first', 'own_last', 'end_path', 'end_net')}
                up = np.mean([r['own_last'] > r['own_first'] for r in rs])
                print(f'{v:14s} {len(rs):4d} episodes   score '
                      f'{m["own_first"]:6.2f} -> {m["own_last"]:6.2f} (rose in '
                      f'{100 * up:.0f}%)   path {100 * m["end_path"]:5.1f} cm, '
                      f'net {100 * m["end_net"]:5.1f} cm')
        print('\nnew cube placed after getting stuck, by the most cubes in '
              'place until then')
        for v in VARIANTS:
            rs = [r for r in rows if r['variant'] == v]
            print(f'{v:14s} ' + '   '.join(
                f'{c}: {100 * tot(rs, f"freed_at_{c}") / k:3.0f}% of {k:<4.0f}'
                if (k := tot(rs, f'stuck_at_{c}')) else f'{c}:    - of 0   '
                for c in range(N)))


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:])

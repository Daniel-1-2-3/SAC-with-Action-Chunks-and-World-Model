""" Analysis for the robomimic runs (launch_robomimic.sh): tasks tr/th x
    4 methods x 3 seeds, 1M offline + 1M online, with the bonus
    diagnostics on for sqc and explore.

    Prints, per task/method/seed: every eval row; the paired
    explore-vs-sqc per-seed differences; and, from the diagnostic shards,
    100k-step blocks of: fraction of picks changed, mean value given up,
    mean pick rank, bonus spread / sigma_Q, sigma_Q, mean d, mean
    executed-chunk prediction error and its correlation with d, the probe
    d / prediction error on the fixed offline vs rolling online sets, and
    the task-stage signals. Everything read from files the runs wrote.

    --qc-sanity: print the transport offline-qc eval success next to
    ACH's reported 13+-4 for QC after offline training on transport-MH
    (ACH paper, Value-Guided Adaptive Action Chunking, arXiv 2605.10044).

    Usage: python analyze_robomimic.py [/workspace/robomimic] [--qc-sanity]
"""

import csv
import glob
import json
import pathlib
import sys

import numpy as np

TASKS = ('tr', 'th')
METHODS = ('qc', 'qcfql', 'sqc', 'explore')
SEEDS = (0, 1, 2)
BLOCK = 100_000

STAGE_NAMES = {
    'tr': ('payload_in_target_bin', 'trash_in_trash_bin',
           'payload_lifted[derived]', 'lid_removed[derived]'),
    'th': ('frame_assembled', 'tool_on_frame', '-', '-'),
}


def read_eval(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def qc_sanity(base):
    p = base / 'tr' / 'offline_qc'
    print('=== QC sanity: offline success on transport-MH vs ACH (13+-4) ===')
    found = False
    for s in SEEDS:
        f = p / f'seed{s}' / 'eval_log.csv'
        if not f.exists():
            print(f'  seed{s}: no eval log yet ({f})')
            continue
        rows = read_eval(f)
        if rows:
            found = True
            last = rows[-1]
            print(f"  seed{s}: final offline eval success "
                  f"{float(last['success_rate']) * 100:.1f}% at step "
                  f"{last['env_step']} "
                  f"(all evals: "
                  f"{[round(float(r['success_rate']) * 100, 1) for r in rows]})")
    if found:
        print('  ACH reports QC at 13+-4 (%) after offline training on '
              'transport-MH. If the numbers above are far off, stop and '
              'report before launching branches.')


def load_diag_blocks(seed_dir):
    """ Per-100k-block stats from the decision shards (+ probe and
        wm-split rows). Rows are ACCUMULATED per block across every shard
        first and the stats computed once from the concatenation -- a
        block spanning two shards is one block (the old per-shard
        r.update overwrote it; proven fixed by
        checks/analyze_blocks_check). Also computes, per decision, the
        counterfactual pick cf_idx = argmax(critic_scores + bonus_vec):
        for sqc the pick explore's rule WOULD have made; for explore a
        cross-check that should equal the logged pick up to float-rounding
        ties (reported as cf_vs_logged_mismatch). """
    acc = {}
    keys = ('changed', 'value_given_up', 'rank', 'ratio', 'sigma_q',
            'd_mean', 'exec_pred_error', 'exec_d', 'idx', 'crit_idx',
            'stage', 'critic_scores', 'bonus_vec')
    for sh in sorted(glob.glob(str(seed_dir / 'diag' / 'decisions_*.npz'))):
        d = np.load(sh)
        b = (d['step'] // BLOCK).astype(int)
        for blk in np.unique(b):
            m = b == blk
            a = acc.setdefault(int(blk), {k: [] for k in keys})
            for k in keys:
                a[k].append(d[k][m])
    blocks = {}
    for blk, a in acc.items():
        c = {k: np.concatenate(v) for k, v in a.items()}
        cs = c['critic_scores'].astype(np.float64)
        bv = c['bonus_vec'].astype(np.float64)
        cf = np.argmax(cs + bv, axis=1)
        crit = c['crit_idx'].astype(int)
        rows = np.arange(len(cf))
        order = np.argsort(-cs, axis=1, kind='stable')
        cf_rank = np.argmax(order == cf[:, None], axis=1)
        fin = np.isfinite(c['exec_pred_error'])
        entry = {
            'n': len(cf),
            'frac_changed': float(c['changed'].mean()),
            'value_given_up': float(c['value_given_up'].mean()),
            'rank': float(c['rank'].mean()),
            'ratio': float(c['ratio'].mean()),
            'sigma_q': float(c['sigma_q'].mean()),
            'd_mean': float(c['d_mean'].mean()),
            'pred_err': (float(c['exec_pred_error'][fin].mean())
                         if fin.any() else float('nan')),
            'corr_d_err': float('nan'),
            'stage': c['stage'],
            'cf_frac_changed': float((cf != crit).mean()),
            'cf_value_given_up': float(
                (cs[rows, crit] - cs[rows, cf]).mean()),
            'cf_rank': float(cf_rank.mean()),
            'cf_vs_logged_mismatch': float(
                (cf != c['idx'].astype(int)).mean()),
        }
        if fin.sum() > 2:
            x = c['exec_d'][fin]
            y = c['exec_pred_error'][fin]
            if x.std() > 0 and y.std() > 0:
                entry['corr_d_err'] = float(np.corrcoef(x, y)[0, 1])
        blocks[blk] = entry
    probe = seed_dir / 'diag' / 'probe.jsonl'
    if probe.exists():
        for line in open(probe):
            row = json.loads(line)
            blk = int(row['step'] // BLOCK)
            if blk in blocks:
                blocks[blk].setdefault('probes', []).append(row)
    split = seed_dir / 'diag' / 'wm_split.jsonl'
    if split.exists():
        for line in open(split):
            row = json.loads(line)
            blk = int(row['step'] // BLOCK)
            if blk in blocks:
                blocks[blk].setdefault('splits', []).append(row)
    return blocks


def main(base, want_sanity):
    base = pathlib.Path(base)
    if want_sanity:
        qc_sanity(base)
        return 0
    for task in TASKS:
        seed_means = {}
        for method in METHODS:
            seed_means[method] = {}
            for s in SEEDS:
                p = base / task / method / f'seed{s}' / 'eval_log.csv'
                if not p.exists():
                    print(f'[{task}/{method}/seed{s}] MISSING {p}')
                    continue
                rows = read_eval(p)
                if not rows:
                    continue
                succ = [float(r['success_rate']) for r in rows]
                seed_means[method][s] = sum(succ) / len(succ)
                print(f'--- {task}/{method}/seed{s} ({len(rows)} evals)')
                for r in rows:
                    print(f"  step {int(r['env_step']):>8d}  success "
                          f"{float(r['success_rate']):.4f}  return "
                          f"{float(r['mean_return']):.3f}")
                print(f'  mean_eval_success {seed_means[method][s]:.4f}  '
                      f'final {succ[-1]:.4f}')

        print(f'\n----- {task}: paired per-seed mean eval success, '
              f'explore vs sqc -----')
        common = sorted(set(seed_means.get('explore', {}))
                        & set(seed_means.get('sqc', {})))
        wins = 0
        for s in common:
            va = seed_means['explore'][s]
            vb = seed_means['sqc'][s]
            wins += int(va > vb)
            print(f'  seed{s}: explore {va:.4f}  sqc {vb:.4f}  '
                  f'diff {va - vb:+.4f}')
        if common:
            print(f'  seeds where explore > sqc: {wins}/{len(common)}')

        for method in ('sqc', 'explore'):
            for s in SEEDS:
                sd = base / task / method / f'seed{s}'
                if not (sd / 'diag').exists():
                    continue
                blocks = load_diag_blocks(sd)
                if not blocks:
                    continue
                print(f'\n===== {task}/{method}/seed{s}: diagnostics in '
                      f'{BLOCK // 1000}k-step blocks =====')
                print(f'{"blk":>4} {"n":>6} {"chg":>6} {"give_up":>9} '
                      f'{"rank":>5} {"bon/sq":>8} {"sigma_q":>8} '
                      f'{"d_mean":>9} {"prederr":>9} {"corr":>6} '
                      f'{"d_off":>9} {"d_on":>9}')
                for blk in sorted(blocks):
                    r = blocks[blk]
                    probes = r.get('probes', [])

                    def pmean(key):
                        vals = [p[key] for p in probes if key in p]
                        return float(np.mean(vals)) if vals \
                            else float('nan')

                    print(f'{blk:>4} {r["n"]:>6} '
                          f'{r["frac_changed"]:>6.3f} '
                          f'{r["value_given_up"]:>9.4f} '
                          f'{r["rank"]:>5.2f} {r["ratio"]:>8.4f} '
                          f'{r["sigma_q"]:>8.4f} {r["d_mean"]:>9.3e} '
                          f'{r["pred_err"]:>9.3e} {r["corr_d_err"]:>6.2f} '
                          f'{pmean("offline_d"):>9.3e} '
                          f'{pmean("online_d"):>9.3e}')
                    print(f'       probe pred error: offline '
                          f'{pmean("offline_pred_error"):.3e}  online '
                          f'{pmean("online_pred_error"):.3e}')
                    cf_note = (f'  cf_vs_logged_mismatch '
                               f'{r["cf_vs_logged_mismatch"]:.4f}'
                               if method == 'explore' else '')
                    print(f'       counterfactual: frac_changed '
                          f'{r["cf_frac_changed"]:.3f}  value_given_up '
                          f'{r["cf_value_given_up"]:.4f}  rank '
                          f'{r["cf_rank"]:.2f}{cf_note}')
                    splits = r.get('splits', [])

                    def smean(key):
                        vals = [s[key] for s in splits
                                if s.get(key) is not None]
                        return float(np.mean(vals)) if vals \
                            else float('nan')

                    if splits:
                        print(f'       wm split: cons fon '
                              f'{smean("cons_forced_online"):.3e} / roff '
                              f'{smean("cons_ring_offline"):.3e} / ron '
                              f'{smean("cons_ring_online"):.3e}   rew fon '
                              f'{smean("rew_forced_online"):.3e} / roff '
                              f'{smean("rew_ring_offline"):.3e} / ron '
                              f'{smean("rew_ring_online"):.3e}')
                    st = r['stage']
                    fin = np.isfinite(st).all(axis=1)
                    if fin.any():
                        means = st[fin].mean(axis=0)
                        names = STAGE_NAMES[task]
                        print('       stages: ' + '  '.join(
                            f'{n}={v:.3f}' for n, v in zip(names, means)
                            if n != '-'))
    return 0


if __name__ == '__main__':
    args = [a for a in sys.argv[1:]]
    want = '--qc-sanity' in args
    args = [a for a in args if a != '--qc-sanity']
    sys.exit(main(args[0] if args else '/workspace/robomimic', want))

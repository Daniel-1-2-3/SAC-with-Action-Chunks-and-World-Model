""" The kill-test verdict, computed ONLY from the local CSVs the branch
    runs wrote (never from wandb). Layout expected under --root:

        <root>/control/run_info.json,  <root>/control/seed<k>/episodes.csv
        <root>/explore_v1/...          and seed<k>/eval_log.csv

    for seeds 0-5. Refuses to run if any expected file, seed, arm, env
    name or dataset hash is missing or wrong.

    Fixed rules (the brief's Part 7, with the agreed updates):
    - discovery step = end_step of the FIRST training episode with
      success_ever = 1; a branch that never discovers is censored at the
      online-step budget (500k) and counts as 500k.
    - ALIVE iff (a) the explore branch discovers EARLIER in at least 5 of
      6 seeds, (b) the mean paired difference (explore - control) is at
      most -100000 steps, and (c) the mean paired difference in final
      eval success (explore - control) is at least -0.05.

    Usage: python analyze_explore.py --root /workspace/explore_kill
"""

import argparse
import csv
import json
import pathlib
import sys

ARMS = ('control', 'explore_v1')
SEEDS = (0, 1, 2, 3, 4, 5)
OFFICIAL_HASHES = {
    'cube-triple-play-v0.npz':
        '4e09a9f5ba7eaba59350dbef7e85887b9a2746490c69eaa83af34a3f9029202b',
    'cube-triple-play-v0-val.npz':
        'bd6cb3817fc464d7afc50bd90d766f353bc5b8d097579c70afe680a9aa0404a6',
}
EXPECTED_ENV = 'cube-triple-play-singletask-task4-v0'


def die(msg):
    raise SystemExit(f'REFUSING TO RUN: {msg}')


def read_csv(path):
    if not path.exists():
        die(f'missing file {path}')
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def load_arm(root, arm):
    arm_dir = root / arm
    info_path = arm_dir / 'run_info.json'
    if not info_path.exists():
        die(f'missing file {info_path}')
    with open(info_path) as f:
        info = json.load(f)
    if info.get('arm') != arm:
        die(f'{info_path}: arm is {info.get("arm")!r}, expected {arm!r}')
    if info.get('env_name') != EXPECTED_ENV:
        die(f'{info_path}: env_name is {info.get("env_name")!r}, expected '
            f'{EXPECTED_ENV!r}')
    if sorted(info.get('seeds', [])) != list(SEEDS):
        die(f'{info_path}: seeds are {info.get("seeds")}, expected '
            f'{list(SEEDS)}')
    hashes = info.get('dataset_hashes', {})
    for fname, expected in OFFICIAL_HASHES.items():
        if fname not in hashes:
            die(f'{info_path}: no recorded hash for {fname}')
        if hashes[fname] != expected:
            die(f'{info_path}: {fname} hash {hashes[fname]} != official '
                f'{expected}')
    budget = int(info['num_online_steps'])

    out = {}
    for s in SEEDS:
        episodes = read_csv(arm_dir / f'seed{s}' / 'episodes.csv')
        evals = read_csv(arm_dir / f'seed{s}' / 'eval_log.csv')
        if not evals:
            die(f'{arm}/seed{s}/eval_log.csv is empty')
        for row in episodes:
            if row['arm'] != arm or int(row['seed']) != s:
                die(f'{arm}/seed{s}/episodes.csv row carries '
                    f'arm={row["arm"]} seed={row["seed"]}')
        discovery = budget
        for row in episodes:
            if int(row['success_ever']) == 1:
                discovery = int(row['end_step'])
                break
        final_eval = float(evals[-1]['success_rate'])
        beta_active = [float(r['beta_active']) for r in episodes]
        changed = [float(r['frac_bonus_changed_pick']) for r in episodes]
        out[s] = {'discovery': discovery, 'censored': discovery >= budget,
                  'final_eval': final_eval,
                  'mean_beta_active': (sum(beta_active)
                                       / max(len(beta_active), 1)),
                  'mean_changed': sum(changed) / max(len(changed), 1)}
    return out, budget


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    args = ap.parse_args()
    root = pathlib.Path(args.root)

    data = {}
    budgets = set()
    for arm in ARMS:
        data[arm], budget = load_arm(root, arm)
        budgets.add(budget)
    if len(budgets) != 1:
        die(f'arms disagree on the online budget: {budgets}')
    budget = budgets.pop()

    print(f'{"seed":>4} {"ctrl discovery":>15} {"expl discovery":>15} '
          f'{"diff":>9} {"ctrl final":>11} {"expl final":>11}')
    diffs, ev_diffs, earlier = [], [], 0
    for s in SEEDS:
        c, e = data['control'][s], data['explore_v1'][s]
        d = e['discovery'] - c['discovery']
        diffs.append(d)
        ev_diffs.append(e['final_eval'] - c['final_eval'])
        earlier += int(d < 0)
        cc = ' (censored)' if c['censored'] else ''
        ce = ' (censored)' if e['censored'] else ''
        print(f'{s:>4} {c["discovery"]:>15}{cc} {e["discovery"]:>15}{ce} '
              f'{d:>9} {c["final_eval"]:>11.3f} {e["final_eval"]:>11.3f}')
    mean_diff = sum(diffs) / len(diffs)
    mean_ev = sum(ev_diffs) / len(ev_diffs)
    print(f'\nearlier discovery (explore before control): {earlier}/6 seeds')
    print(f'mean paired discovery difference (explore - control): '
          f'{mean_diff:.0f} steps (ALIVE needs <= -100000)')
    print(f'mean paired final-eval-success difference (explore - control): '
          f'{mean_ev:+.4f} (ALIVE needs >= -0.05)')
    g = [data['explore_v1'][s]['mean_beta_active'] for s in SEEDS]
    ch = [data['explore_v1'][s]['mean_changed'] for s in SEEDS]
    print(f'mechanism: the explore arm ran with the bonus active in '
          f'{sum(g) / len(g):.2f} of episodes (bandit g), and the bonus '
          f'changed the executed pick in {sum(ch) / len(ch):.3f} of its '
          f'decisions.')
    alive = earlier >= 5 and mean_diff <= -100000 and mean_ev >= -0.05
    print(f'\nVERDICT: {"ALIVE" if alive else "KILLED"}')
    print('6 seeds, 500k online steps; a kill test, not a significance '
          'test. Censored branches count as 500k.')
    return 0


if __name__ == '__main__':
    sys.exit(main())

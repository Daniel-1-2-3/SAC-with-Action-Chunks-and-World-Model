""" Pull the ACTUAL run configs of the six Sep-16 wandb runs (ground
    truth -- not the yaml defaults) and diff them key by key against the
    kill test's config.

    Runs on the pod (needs wandb login + network). Writes everything it
    reads to --out (JSON), then prints:
      1. per run: wandb id, created time, and the commit wandb recorded
      2. keys on which the six Sep runs disagree among themselves
      3. key-by-key diff: Sep run configs vs the kill-test config
         (built by the repo's own loader from configs.yaml defaults plus
         the dotted overrides given after `--`, i.e. the same overrides
         the kill launch used).

    Usage (JAX venv or training venv, repo root):
      python jax_engine/checks/pull_wandb_configs.py \
          --out /workspace/explore_diff/wandb_sep16_configs.json -- \
          --general.env_name=cube-triple-play-singletask-task4-v0 \
          --general.num_offline_steps=1000000 ...
"""

import argparse
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

DEFAULT_RUNS = ['t4_wm_explore_s0', 't4_combined_s0',
                't4_wm_explore_s1', 't4_combined_s1',
                't4_wm_explore_s2', 't4_combined_s2']


def flat(d, prefix=''):
    out = {}
    for k, v in d.items():
        key = f'{prefix}.{k}' if prefix else str(k)
        if isinstance(v, dict):
            out.update(flat(v, key))
        else:
            out[key] = v
    return out


def norm_key(k):
    return str(k).replace('/', '.')


def main():
    argv = sys.argv[1:]
    kill_argv = []
    if '--' in argv:
        i = argv.index('--')
        argv, kill_argv = argv[:i], argv[i + 1:]

    ap = argparse.ArgumentParser()
    ap.add_argument('--entity', default=None,
                    help='wandb entity; default = the logged-in default')
    ap.add_argument('--project', default='seed-task-testing')
    ap.add_argument('--runs', nargs='+', default=DEFAULT_RUNS)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)

    # Kill-test config first (fails fast on a bad override, before any
    # network call).
    from sac_chunked.experiment import load_config
    kill_cfg = load_config(REPO, argv=kill_argv)
    try:
        kill_flat = {norm_key(k): v for k, v in dict(kill_cfg.flat).items()}
    except AttributeError:
        kill_flat = {norm_key(k): v
                     for k, v in flat(dict(kill_cfg)).items()}
    print(f'kill-test config loaded: {len(kill_flat)} keys '
          f'(overrides: {kill_argv})')

    import wandb
    api = wandb.Api()
    path = (f'{args.entity}/{args.project}' if args.entity
            else args.project)

    pulled = {}
    for name in args.runs:
        runs = list(api.runs(path, filters={'display_name': name}))
        if not runs:
            print(f'NOT FOUND: {name} in {path}')
            continue
        runs.sort(key=lambda r: r.created_at)
        r = runs[-1]
        if len(runs) > 1:
            print(f'NOTE: {len(runs)} runs named {name}; using the newest '
                  f'({r.id}, created {r.created_at})')
        pulled[name] = {
            'id': r.id, 'created_at': str(r.created_at),
            'commit': getattr(r, 'commit', None),
            'state': r.state,
            'config': {norm_key(k): v for k, v in dict(r.config).items()},
        }
        print(f'{name}: id={r.id} created={r.created_at} '
              f'commit={pulled[name]["commit"]} state={r.state}')

    out = {'runs': pulled, 'kill_config': kill_flat,
           'kill_overrides': kill_argv}
    outp = pathlib.Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, 'w') as f:
        json.dump(out, f, indent=2, sort_keys=True, default=str)
    print(f'\nwrote {outp}')

    if not pulled:
        sys.exit('no runs pulled -- nothing to diff')

    # 2. keys on which the Sep runs disagree among themselves
    names = list(pulled)
    all_keys = sorted({k for n in names for k in pulled[n]['config']})
    print('\n== Sep runs disagreeing among themselves ==')
    any_dis = False
    for k in all_keys:
        vals = {n: pulled[n]['config'].get(k, '<missing>') for n in names}
        if len({json.dumps(v, sort_keys=True, default=str)
                for v in vals.values()}) > 1:
            any_dis = True
            print(f'  {k}: ' + '  '.join(f'{n}={vals[n]!r}' for n in names))
    if not any_dis:
        print('  (none)')

    # 3. Sep vs kill test, key by key (skip run bookkeeping keys)
    skip = {'general.run_name', 'general.out_dir', 'general.wandb_project',
            'general.wandb_mode', 'seed'}
    print('\n== Sep run config vs kill-test config ==')
    ref = pulled[names[0]]['config']
    keys = sorted(set(ref) | set(kill_flat))
    for k in keys:
        if k in skip:
            continue
        a = ref.get(k, '<missing in Sep>')
        b = kill_flat.get(k, '<missing in kill config>')
        same = json.dumps(a, sort_keys=True, default=str) == \
            json.dumps(b, sort_keys=True, default=str)
        if not same:
            print(f'  DIFF {k}: sep={a!r}  kill={b!r}')
    print('  (keys not printed are identical; Sep reference run: '
          f'{names[0]})')


if __name__ == '__main__':
    main()

""" Compare two engine checkpoints entry by entry: per differing leaf the
    max abs and max relative difference (relative to the first file's leaf
    scale), worst first, plus the host-state ('extra') comparison. Read
    only -- no training state is touched.

    Usage:
      python jax_engine/checks/diff_checkpoints.py A.ckpt B.ckpt [--top 20]
"""

import argparse
import pickle

import numpy as np


def leaves_with_paths(tree, prefix=''):
    if isinstance(tree, dict):
        for k in tree:
            yield from leaves_with_paths(tree[k], f'{prefix}.{k}')
    elif isinstance(tree, (list, tuple)):
        for i, v in enumerate(tree):
            yield from leaves_with_paths(v, f'{prefix}[{i}]')
    else:
        yield prefix, tree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--top', type=int, default=20)
    args = ap.parse_args()
    with open(args.a, 'rb') as f:
        A = pickle.load(f)
    with open(args.b, 'rb') as f:
        B = pickle.load(f)

    la = list(leaves_with_paths(A['stacked']))
    lb = list(leaves_with_paths(B['stacked']))
    assert [p for p, _ in la] == [p for p, _ in lb], \
        'checkpoint structures differ'
    rows = []
    equal = 0
    for (path, xa), (_, xb) in zip(la, lb):
        xa = np.asarray(xa, np.float64)
        xb = np.asarray(xb, np.float64)
        if xa.shape != xb.shape:
            rows.append((float('inf'), float('inf'), path + ' SHAPE'))
            continue
        if np.array_equal(xa, xb):
            equal += 1
            continue
        d = np.abs(xa - xb)
        scale = max(float(np.abs(xa).max()), 1e-12)
        rows.append((float(d.max()), float(d.max()) / scale, path))
    rows.sort(reverse=True)
    print(f'{len(la)} leaves: {equal} bitwise equal, {len(rows)} differ')
    print(f'{"max |diff|":>12} {"max rel":>12}  entry')
    for mad, rel, path in rows[:args.top]:
        print(f'{mad:12.4e} {rel:12.4e}  {path}')
    if len(rows) > args.top:
        print(f'... and {len(rows) - args.top} more differing entries')

    ea, eb = A.get('extra', {}), B.get('extra', {})
    for k in sorted(set(ea) | set(eb)):
        same = repr(ea.get(k)) == repr(eb.get(k))
        print(f'extra[{k!r}]: {"identical" if same else "DIFFERS"}')


if __name__ == '__main__':
    main()

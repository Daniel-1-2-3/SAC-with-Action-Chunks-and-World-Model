""" Proof for analyze_robomimic.load_diag_blocks: a 100k block whose
    decision rows SPAN TWO SHARDS must aggregate over all its rows (the
    earlier per-shard r.update() kept only the LAST shard's stats).
    Builds a synthetic seed dir with two shards, where block 1 has 2 rows
    in shard 0 and 3 rows in shard 1, and checks every reported stat
    against a hand computation over the concatenated rows -- including
    the counterfactual fields (cf_idx = argmax(critic + bonus)).

    Usage: python -m jax_engine.checks.analyze_blocks_check
"""

import pathlib
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import analyze_robomimic as ar  # noqa: E402


def shard(steps, changed, vgu, cs_rows, bv_rows, idx, crit):
    n = len(steps)
    return dict(
        step=np.asarray(steps), decision=np.arange(n),
        idx=np.asarray(idx), crit_idx=np.asarray(crit),
        changed=np.asarray(changed), rank=np.zeros(n),
        value_given_up=np.asarray(vgu, np.float64),
        sigma_q=np.full(n, 2.0), d_mean=np.full(n, 3.0),
        d_std=np.zeros(n), d_min=np.zeros(n), d_max=np.zeros(n),
        bonus_std=np.zeros(n), ratio=np.full(n, 0.5),
        w=np.ones(n), exec_pred_error=np.full(n, 1.5),
        exec_d=np.linspace(0.1, 0.9, n),
        stage=np.zeros((n, 4)),
        critic_scores=np.asarray(cs_rows, np.float32),
        d_vec=np.zeros((n, 4), np.float32),
        bonus_vec=np.asarray(bv_rows, np.float32))


def main():
    d = pathlib.Path(tempfile.mkdtemp()) / 'seedX'
    (d / 'diag').mkdir(parents=True)
    # 4 candidates for compactness. Block 1 rows: changed pattern
    # [1, 0] in shard 0 and [0, 0, 1] in shard 1 -> mean 0.4; the old
    # per-shard overwrite would report 1/3.
    cs = [[1., 0., 0., 0.]] * 2 + [[0., 2., 0., 0.]] * 2
    bv = [[0., 0., 3., 0.]] * 2 + [[0., 0., 0., 0.]] * 2
    np.savez(d / 'diag' / 'decisions_00000.npz',
             **shard([50_000, 60_000, 150_000, 160_000],
                     [0, 0, 1, 0], [0., 0., 5., 7.], cs, bv,
                     idx=[0, 0, 2, 1], crit=[0, 0, 1, 1]))
    cs2 = [[0., 2., 0., 0.]] * 3 + [[9., 0., 0., 0.]]
    bv2 = [[0., 0., 0., 4.]] * 3 + [[0., 0., 0., 0.]]
    np.savez(d / 'diag' / 'decisions_00001.npz',
             **shard([170_000, 180_000, 190_000, 250_000],
                     [0, 0, 1, 0], [1., 1., 1., 0.], cs2, bv2,
                     idx=[1, 1, 3, 0], crit=[1, 1, 1, 0]))

    blocks = ar.load_diag_blocks(d)
    ok = True

    def check(name, got, want):
        nonlocal ok
        good = np.isclose(got, want, rtol=0, atol=1e-12)
        print(f'  {name}: got {got} want {want} '
              f'{"OK" if good else "WRONG"}')
        ok &= bool(good)

    print('block 1 (rows in BOTH shards):')
    b1 = blocks[1]
    check('n', b1['n'], 5)
    check('frac_changed', b1['frac_changed'], 2 / 5)
    check('value_given_up', b1['value_given_up'],
          (5. + 7. + 1. + 1. + 1.) / 5)
    # Block-1 rows are shard0's rows 2,3 (steps 150k,160k) and shard1's
    # rows 0,1,2 (170k..190k).
    #   shard0 rows 2,3: cs [0,2,0,0], bv [0,0,0,0] -> cf = 1
    #   shard1 rows 0-2: cs [0,2,0,0], bv [0,0,0,4] -> cf = 3
    # crit = [1,1,1,1,1] -> cf != crit on the 3 shard1 rows: 3/5.
    check('cf_frac_changed', b1['cf_frac_changed'], 3 / 5)
    # cf value given up: cs[crit]-cs[cf] = 0, 0, 2, 2, 2 -> mean 6/5.
    check('cf_value_given_up', b1['cf_value_given_up'], 6 / 5)
    # logged idx over block 1 = [2, 1, 1, 1, 3]; cf = [1, 1, 3, 3, 3]
    # -> mismatches at rows 0, 2, 3: 3/5.
    check('cf_vs_logged_mismatch', b1['cf_vs_logged_mismatch'], 3 / 5)
    print('block 0:')
    check('n', blocks[0]['n'], 2)
    print('block 2:')
    check('n', blocks[2]['n'], 1)
    check('cf_frac_changed', blocks[2]['cf_frac_changed'], 0.0)
    print(f'\nanalyze_blocks_check: {"PASS" if ok else "FAIL"}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

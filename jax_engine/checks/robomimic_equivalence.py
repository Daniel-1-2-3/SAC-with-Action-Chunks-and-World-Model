""" Robomimic port equivalence (the robomimic brief's Part 2 gate):

    A. the dataset arrays produced by jax_engine.robomimic_utils.get_dataset
       must equal the official qc repo's envs/robomimic_utils.get_dataset
       output EXACTLY (bitwise, every field), and
    B. one env reset plus K fixed action steps must give the same
       observation sequence from our wrapper as from the official wrapper.

    Each environment build runs in its own subprocess: the official
    wrapper's seed() seeds GLOBAL numpy, so reset randomness is
    process-state -- separate processes with identical seeding make the
    two implementations' draws comparable.

    Usage:
        python -m jax_engine.checks.robomimic_equivalence \
            <env_name> [official_repo] [dataset_root]
    e.g. env_name transport-mh-low_dim, official_repo
    /home/user/qc_official/qc, dataset_root /workspace/robomimic_data
    (None = the official ~/.robomimic layout; a symlink there works).
"""

import pathlib
import subprocess
import sys
import tempfile

import numpy as np

K_STEPS = 10

ROLL = r'''
import sys, numpy as np
impl, env_name, out, repo, root = sys.argv[1:6]
if impl == "official":
    sys.path.insert(0, repo)
    from envs.robomimic_utils import make_env
    env = make_env(env_name, seed=0)
else:
    from jax_engine.robomimic_utils import make_env
    env = make_env(env_name, seed=0,
                   dataset_root=None if root == "None" else root)
obs0, _ = env.reset()
acts = np.random.default_rng(123).uniform(
    -1, 1, (int(sys.argv[6]), env.action_space.shape[0]))
seq = [obs0]
rs, ts = [], []
for a in acts:
    o, r, term, trunc, info = env.step(a.astype(np.float64))
    seq.append(o); rs.append(r); ts.append((term, trunc, info["success"]))
np.savez(out, obs=np.stack(seq), rewards=np.array(rs),
         flags=np.array(ts, dtype=np.float64))
print(impl, "rolled", len(seq), "obs")
'''


def main(env_name, repo='/home/user/qc_official/qc', root=None):
    here = pathlib.Path(__file__).resolve().parents[2]

    # ---- A: dataset arrays
    sys.path.insert(0, str(here))
    from jax_engine.robomimic_utils import get_dataset
    ours = get_dataset(env_name, dataset_root=root)
    sys.path.insert(0, repo)
    from envs.robomimic_utils import get_dataset as official_get_dataset, \
        make_env as official_make_env  # noqa: F401 (env built in subproc)
    import envs.robomimic_utils  # noqa: F401
    # The official get_dataset signature is (env, env_name); env is only
    # used for env.action_space.sample() into a dead variable, so a stub
    # with an action_space suffices and avoids a second robosuite build.
    class _Stub:
        class action_space:  # noqa: N801
            @staticmethod
            def sample():
                return None
    theirs = official_get_dataset(_Stub, env_name)
    fields = ('observations', 'actions', 'rewards', 'terminals', 'masks',
              'next_observations')
    ok = True
    for f in fields:
        a, b = np.asarray(ours[f]), np.asarray(theirs[f])
        same = a.shape == b.shape and np.array_equal(a, b)
        print(f'A {f:>17}: shapes {a.shape} vs {b.shape} '
              f'{"BITWISE EQUAL" if same else "MISMATCH"}')
        ok &= same

    # ---- B: env rollout obs
    outs = {}
    for impl in ('official', 'ours'):
        out = tempfile.NamedTemporaryFile(suffix='.npz', delete=False).name
        subprocess.run(
            [sys.executable, '-c', ROLL, impl, env_name, out, repo,
             str(root), str(K_STEPS)],
            check=True, cwd=str(here))
        outs[impl] = np.load(out)
    for f in ('obs', 'rewards', 'flags'):
        a, b = outs['official'][f], outs['ours'][f]
        same = a.shape == b.shape and np.array_equal(a, b)
        print(f'B {f:>17}: shapes {a.shape} vs {b.shape} '
              f'{"BITWISE EQUAL" if same else "MISMATCH"}')
        ok &= same

    print(f'\nrobomimic_equivalence [{env_name}]: '
          f'{"PASS" if ok else "FAIL"}')
    return 0 if ok else 1


if __name__ == '__main__':
    a = sys.argv[1:]
    sys.exit(main(a[0],
                  a[1] if len(a) > 1 else '/home/user/qc_official/qc',
                  a[2] if len(a) > 2 else None))

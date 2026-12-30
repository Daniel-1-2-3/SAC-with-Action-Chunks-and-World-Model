""" Offline data: which files, how they are loaded, and their checksums.

    general.dataset_dir set (the 10M cube-quadruple data): a folder of files
    of 1M steps each, used in turn, a new one every dataset_replace_interval
    offline steps, as official QC does. Not set: OGBench's own single file,
    downloaded into ~/.ogbench/data if missing. """

import glob
import hashlib
import os

import numpy as np

URL = 'https://rail.eecs.berkeley.edu/datasets/ogbench'

# Checksums of the official single-file datasets.
OFFICIAL = {
    'cube-triple-play-v0.npz':
        '4e09a9f5ba7eaba59350dbef7e85887b9a2746490c69eaa83af34a3f9029202b',
    'puzzle-4x4-play-v0.npz':
        '396a029c4c347498eed3e21cd85f99c72c56f786e84c29787715808f27cdfe8a',
    'cube-quadruple-play-v0.npz':
        '31053b04f5adbedaf9a5abef467057b2c216b0b3f8664cf3137b9891ee32a6ed',
}


def files(general):
    """ The dataset files in the order they are used. """
    if general.dataset_dir:
        paths = [p for p in sorted(glob.glob(os.path.join(
            os.path.expanduser(general.dataset_dir), '*.npz')))
            if not p.endswith('-val.npz')]
        if int(general.num_datasets):
            paths = paths[:int(general.num_datasets)]
        assert paths, f'no dataset files in {general.dataset_dir}'
        return paths
    name = f'{general.env_name.split("-singletask")[0]}-v0.npz'
    path = os.path.expanduser(f'~/.ogbench/data/{name}')
    if not os.path.exists(path):
        import requests
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f'downloading {URL}/{name}', flush=True)
        with requests.get(f'{URL}/{name}', stream=True) as r:
            r.raise_for_status()
            with open(path + '.part', 'wb') as f:
                for block in r.iter_content(1 << 20):
                    f.write(block)
        os.replace(path + '.part', path)
    return [path]


def checksums(paths):
    """ {file name: sha256}, refusing a changed official file. """
    out = {}
    for p in paths:
        with open(p, 'rb') as f:
            out[os.path.basename(p)] = h = hashlib.file_digest(
                f, 'sha256').hexdigest()
        print(f'dataset {p} sha256 {h}')
        good = OFFICIAL.get(os.path.basename(p), h)
        if h != good:
            raise SystemExit(f'{p} is not the official file (expected {good})')
    return out


def make_loader(env_name, goals):
    """ load(path) -> the dataset exactly as OGBench builds it for this task
        (rewards and masks from the task's own success rule). goals: also the
        benchmark's goal format of every state (rep) and of the state after
        it (next_rep). """
    import ogbench
    from ogbench.relabel_utils import add_oracle_reps
    from ogbench.utils import load_dataset, relabel_dataset
    parts = env_name.split('-')
    pos = parts.index('singletask')
    task_env_name = '-'.join(parts[:pos - 1] + parts[pos:])
    env = ogbench.make_env_and_datasets(env_name, env_only=True)

    def load(path):
        ds = load_dataset(path, ob_dtype=np.float32, action_dtype=np.float32,
                          compact_dataset=False, add_info=True)
        relabel_dataset(task_env_name, env, ds)
        for k in ('qpos', 'qvel', 'button_states'):
            ds.pop(k, None)
        if goals:
            with np.load(path) as f:
                raw = {k: f[k] for k in ('qpos', 'button_states') if k in f}
                last = f['terminals'].astype(bool)
            add_oracle_reps(task_env_name, env, raw)
            # The file has every state; a row of ds is a state that is not the
            # last of its episode, its successor is the next line of the file.
            row = np.flatnonzero(~last)
            ds['rep'] = raw['oracle_reps'][row]
            ds['next_rep'] = raw['oracle_reps'][row + 1]
            assert len(row) == len(ds['observations'])
        return ds
    return load

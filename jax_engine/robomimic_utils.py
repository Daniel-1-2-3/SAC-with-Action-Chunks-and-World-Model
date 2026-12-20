""" Robomimic support, ported from the official QC repo's
    envs/robomimic_utils.py (github.com/ColinQiyangLi/qc) -- same obs keys,
    same episode caps, same wrapper step/reset semantics, same dataset
    arrays. Two differences in FORM, none in behaviour:

      - robomimic/robosuite/h5py are imported lazily inside the functions
        that need them, so importing this module (run.py does, for
        is_robomimic_env) costs nothing on OGBench runs and works in
        environments without robomimic installed;
      - get_dataset returns a plain dict of numpy arrays instead of the
        official repo's flax Dataset.create(...) of the SAME arrays (the
        equivalence check compares every array against the official
        loader's output), and the dataset root is a parameter instead of
        the hardcoded expanduser('~/.robomimic') (passing None reproduces
        the official path exactly).

    Reward scale: the arrays returned here carry the RAW {0, 1} rewards,
    exactly like the official get_dataset. The official main.py then
    shifts them (offline: main.py:123-127 'penalty_rewards = rewards -
    1.0'; online: main.py:255-259 'int_reward = int_reward - 1.0' on every
    collected transition). The engine applies the same two shifts in
    jax_engine/run.py, so training rewards are {-1, 0} on both phases,
    matching the official scale.

    Episode caps (_get_max_episode_length, official :34-46): lift 300,
    can 300, square 400, transport 800, tool_hang 1000.
"""

import os
from os.path import expanduser

import gymnasium as gym
import numpy as np

LOW_DIM_KEYS = ('robot0_eef_pos',
                'robot0_eef_quat',
                'robot0_gripper_qpos',
                'object')

_OBS_SPEC_INITIALIZED = False


def is_robomimic_env(env_name):
    """ Official :19-24, verbatim logic. """
    if "low_dim" not in env_name:
        return False
    task, dataset_type, hdf5_type = env_name.split("-")
    return task in ("lift", "can", "square", "transport", "tool_hang") \
        and dataset_type in ("mh", "ph")


def _get_max_episode_length(env_name):
    """ Official :34-46, verbatim. """
    if env_name.startswith("lift"):
        return 300
    elif env_name.startswith("can"):
        return 300
    elif env_name.startswith("square"):
        return 400
    elif env_name.startswith("transport"):
        return 800
    elif env_name.startswith("tool_hang"):
        return 1000
    else:
        raise ValueError(f"Unsupported environment: {env_name}")


def _init_obs_spec():
    """ Official :27-31 (module import time there; first use here). """
    global _OBS_SPEC_INITIALIZED
    if _OBS_SPEC_INITIALIZED:
        return
    import robomimic.utils.obs_utils as ObsUtils
    ObsUtils.initialize_obs_modality_mapping_from_dict(
        {"low_dim": LOW_DIM_KEYS})
    _OBS_SPEC_INITIALIZED = True


def _check_dataset_exists(env_name, dataset_root=None):
    """ Official :69-84; dataset_root None = the official ~/.robomimic. """
    task, dataset_type, hdf5_type = env_name.split("-")
    if dataset_type == "mg":
        file_name = "low_dim_sparse_v15.hdf5"
    else:
        file_name = "low_dim_v15.hdf5"
    root = dataset_root if dataset_root else expanduser("~/.robomimic")
    path = os.path.join(root, task, dataset_type, file_name)
    assert os.path.exists(path), path
    return path


def make_env(env_name, seed=0, dataset_root=None):
    """ Official :49-67: env from the dataset file's metadata, wrapped. """
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.file_utils as FileUtils
    _init_obs_spec()
    dataset_path = _check_dataset_exists(env_name, dataset_root)
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path)
    max_episode_length = _get_max_episode_length(env_name)
    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta,
        render=False,
        render_offscreen=False,
    )
    env = RobomimicLowdimWrapper(env, low_dim_keys=LOW_DIM_KEYS,
                                 max_episode_length=max_episode_length)
    env.seed(seed)
    return env


def get_dataset(env_name, dataset_root=None):
    """ Official :86-137: concatenated per-demo arrays, demos sorted by
        their numeric index; RAW {0,1} rewards, dones as terminals, masks
        = 1 - dones. Returns a plain dict (same arrays, same dtypes, same
        order as the official flax Dataset's fields). """
    import h5py
    dataset_path = _check_dataset_exists(env_name, dataset_root)
    rm_dataset = h5py.File(dataset_path, "r")
    demos = list(rm_dataset["data"].keys())
    inds = np.argsort([int(elem[5:]) for elem in demos])
    demos = [demos[i] for i in inds]

    num_timesteps = 0
    for ep in demos:
        num_timesteps += int(rm_dataset[f"data/{ep}/actions"].shape[0])
    print(f"the size of the dataset is {num_timesteps}")

    observations = []
    actions = []
    next_observations = []
    terminals = []
    rewards = []
    masks = []
    for ep in demos:
        a = np.array(rm_dataset["data/{}/actions".format(ep)])
        obs, next_obs = [], []
        for k in LOW_DIM_KEYS:
            obs.append(np.array(rm_dataset[f"data/{ep}/obs/{k}"]))
        for k in LOW_DIM_KEYS:
            next_obs.append(np.array(rm_dataset[f"data/{ep}/next_obs/{k}"]))
        obs = np.concatenate(obs, axis=-1)
        next_obs = np.concatenate(next_obs, axis=-1)
        dones = np.array(rm_dataset["data/{}/dones".format(ep)])
        r = np.array(rm_dataset["data/{}/rewards".format(ep)])

        observations.append(obs.astype(np.float32))
        actions.append(a.astype(np.float32))
        rewards.append(r.astype(np.float32))
        terminals.append(dones.astype(np.float32))
        masks.append(1.0 - dones.astype(np.float32))
        next_observations.append(next_obs.astype(np.float32))
    rm_dataset.close()

    return dict(
        observations=np.concatenate(observations, axis=0),
        actions=np.concatenate(actions, axis=0),
        rewards=np.concatenate(rewards, axis=0),
        terminals=np.concatenate(terminals, axis=0),
        masks=np.concatenate(masks, axis=0),
        next_observations=np.concatenate(next_observations, axis=0),
    )


class RobomimicLowdimWrapper(gym.Env):
    """ Official :140-301, verbatim semantics (gymnasium 5-tuple step;
        reward > 0 ends the episode with success=1; the step cap
        truncates). The video-writer branch is kept but imageio is
        imported only if a video_path is actually passed. """

    def __init__(self, env, normalization_path=None,
                 low_dim_keys=LOW_DIM_KEYS, clamp_obs=False,
                 init_state=None, render_hw=(256, 256),
                 render_camera_name="agentview", max_episode_length=None):
        from gymnasium.spaces import Box
        self.env = env
        self.obs_keys = low_dim_keys
        self.init_state = init_state
        self.render_hw = render_hw
        self.render_camera_name = render_camera_name
        self.video_writer = None
        self.clamp_obs = clamp_obs
        self.max_episode_length = max_episode_length
        self.env_step = 0
        self.n_episodes = 0

        self.normalize = normalization_path is not None
        if self.normalize:
            normalization = np.load(normalization_path)
            self.obs_min = normalization["obs_min"]
            self.obs_max = normalization["obs_max"]
            self.action_min = normalization["action_min"]
            self.action_max = normalization["action_max"]

        low = np.full(env.action_dimension, fill_value=-1.)
        high = np.full(env.action_dimension, fill_value=1.)
        self.action_space = Box(low=low, high=high, shape=low.shape,
                                dtype=low.dtype)
        obs_example = self.get_observation()
        low = np.full_like(obs_example, fill_value=-1)
        high = np.full_like(obs_example, fill_value=1)
        self.observation_space = Box(low=low, high=high, shape=low.shape,
                                     dtype=low.dtype)

    def normalize_obs(self, obs):
        obs = 2 * ((obs - self.obs_min)
                   / (self.obs_max - self.obs_min + 1e-6) - 0.5)
        if self.clamp_obs:
            obs = np.clip(obs, -1, 1)
        return obs

    def unnormalize_action(self, action):
        action = (action + 1) / 2
        return action * (self.action_max - self.action_min) \
            + self.action_min

    def get_observation(self):
        raw_obs = self.env.get_observation()
        raw_obs = np.concatenate([raw_obs[key] for key in self.obs_keys],
                                 axis=0)
        if self.normalize:
            return self.normalize_obs(raw_obs)
        return raw_obs

    def seed(self, seed=None):
        if seed is not None:
            np.random.seed(seed=seed)
        else:
            np.random.seed()

    def reset(self, options={}, **kwargs):
        """ Ignores passed-in arguments like seed (official :225-254).
            One shim the official code never needed: gymnasium's Wrapper
            chain (the engine's ExecutionNoiseWrapper) forwards
            options=None explicitly, which the official dict-default
            signature never saw; treat None as {}. """
        options = options if options is not None else {}
        self.t = 0
        self.episode_return, self.episode_length = 0, 0
        self.n_episodes += 1
        if self.video_writer is not None:
            self.video_writer.close()
            self.video_writer = None
        if "video_path" in options:
            import imageio
            self.video_writer = imageio.get_writer(options["video_path"],
                                                   fps=30)
        new_seed = options.get("seed", None)
        if self.init_state is not None:
            self.env.reset_to({"states": self.init_state})
        elif new_seed is not None:
            self.seed(seed=new_seed)
            self.env.reset()
        else:
            self.env.reset()
        return self.get_observation(), {}

    def step(self, action):
        if self.normalize:
            action = self.unnormalize_action(action)
        raw_obs, reward, done, info = self.env.step(action)
        raw_obs = np.concatenate([raw_obs[key] for key in self.obs_keys],
                                 axis=0)
        if self.normalize:
            obs = self.normalize_obs(raw_obs)
        else:
            obs = raw_obs

        if self.video_writer is not None:
            video_img = self.render(mode="rgb_array")
            self.video_writer.append_data(video_img)

        self.t += 1
        self.env_step += 1
        self.episode_return += reward
        self.episode_length += 1

        if reward > 0.:
            done = True
            info["success"] = 1
        else:
            info["success"] = 0

        if done:
            return obs, reward, True, False, info
        if self.t >= self.max_episode_length:
            return obs, reward, False, True, info
        return obs, reward, False, False, info

    def render(self, mode="rgb_array"):
        h, w = self.render_hw
        return self.env.render(mode=mode, height=h, width=w,
                               camera_name=self.render_camera_name)

    def get_episode_info(self):
        return {"return": self.episode_return,
                "length": self.episode_length}

    def get_info(self):
        return {"env_step": self.env_step, "n_episodes": self.n_episodes}

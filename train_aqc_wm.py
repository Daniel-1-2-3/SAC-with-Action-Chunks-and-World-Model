""" AQC + world-model reconsideration of chunk commitments. AQC's
    training is unchanged from train_aqc.py (bit-identical with the
    triggers disabled -- check W1); the world model decides WHEN a running
    commitment is reconsidered, and AQC's own critics decide what to do
    then.

    See arms/aqc_wm_arm.py for the wiring and configs.yaml (aqc:, wm:)
    for the knobs. Default task: cube-triple task 5.

      python train_aqc_wm.py --general.env_name=cube-triple-play-singletask-task5-v0 \
          --general.run_name=NAME --seed=0 """

import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import pathlib

from arms.aqc_arm import resolve_domain_settings
from arms.aqc_wm_arm import AQCWorldModelArm
from sac_chunked.experiment import load_config, run
from train_aqc import normalized_argv


def main(argv=None):
    folder = pathlib.Path(__file__).resolve().parent
    config = load_config(folder, normalized_argv(argv))
    horizon, scales, expectile = resolve_domain_settings(config)
    # chunk.chunk_len must equal the resolved long horizon before the loop
    # builds the replay and the agent.
    config = config.update({'chunk.chunk_len': horizon,
                            'aqc.horizon': horizon,
                            'aqc.scales': scales,
                            'aqc.expectile': expectile})
    return run(config, AQCWorldModelArm)


if __name__ == '__main__':
    main()

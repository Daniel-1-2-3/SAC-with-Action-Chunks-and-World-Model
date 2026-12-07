""" AQC: Adaptive Q-Chunking (arXiv 2605.05544). Multi-scale critics over
    chunk prefixes, selection by the discount-normalized per-scale
    advantage, variable-length open-loop commitments.

    See arms/aqc_arm.py for the wiring and configs.yaml (aqc:) for the
    knobs. Default task: cube-triple task 5.

      python train_aqc.py --general.env_name=cube-triple-play-singletask-task5-v0 \
          --general.run_name=NAME --seed=0 """

import os
os.environ.setdefault('MUJOCO_GL', 'egl')

import pathlib
import sys

from arms.aqc_arm import AQCArm, resolve_domain_settings
from sac_chunked.experiment import load_config, run


def normalized_argv(argv):
    """ Accept the brief's bracket syntax --aqc.scales=[1,5] by stripping
        the brackets; elements parses the bare comma list. """
    out = []
    for argument in (sys.argv[1:] if argv is None else list(argv)):
        if argument.startswith('--aqc.scales=[') and argument.endswith(']'):
            argument = argument.replace('[', '').replace(']', '')
        out.append(argument)
    return out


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
    return run(config, AQCArm)


if __name__ == '__main__':
    main()

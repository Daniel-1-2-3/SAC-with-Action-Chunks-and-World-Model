""" The shared config loader (configs.yaml plus CLI overrides). """

import pathlib

import elements
import ruamel.yaml as yaml


def load_config(folder, argv=None):
    """ configs.yaml `defaults`, plus any presets named with --configs (none
        are defined today), plus dotted CLI overrides (--chunk.select_n=16). """
    configs_txt = elements.Path(pathlib.Path(folder) / 'configs.yaml').read()
    configs = yaml.YAML(typ='safe').load(configs_txt)
    parsed, other = elements.Flags(configs=['defaults']).parse_known(argv)
    config = elements.Config(configs['defaults'])
    for name in parsed.configs:
        if name != 'defaults':
            config = config.update(configs[name])
    return elements.Flags(config).parse(other)

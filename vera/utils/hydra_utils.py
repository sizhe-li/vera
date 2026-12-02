from typing import Optional
import os
from omegaconf import OmegaConf

from .paths import configuration_path


def _dict_to_str(d: dict) -> str:
    """
    Convert a dictionary to a string without quotes.
    """
    output = "{"
    for key, value in d.items():
        if value is None:
            value = "null"
        output += (
            f"{key}: {_dict_to_str(value) if isinstance(value, dict) else value}, "
        )
    output = output[:-2] + "}"
    return output


def _yaml_to_cli(
    yaml_path: str,
    prefix: Optional[str] = None,
) -> list[str]:
    """
    Convert a yaml file to a list of command line arguments.
    """
    cfg = OmegaConf.load(yaml_path)
    cli = []
    for key, value in OmegaConf.to_container(cfg).items():
        if value is None:
            value = "null"
        cli.append(
            f"++{prefix + '.' if prefix else ''}{key}={_dict_to_str(value) if isinstance(value, dict) else value}"
        )
    return cli


def _config_name_from_argv(argv: list[str]) -> Optional[str]:
    """
    Return the value of `--config-name` / `-cn` if it is on the command line.
    """
    for i, arg in enumerate(argv):
        for flag in ("--config-name", "-cn"):
            if arg == flag and i + 1 < len(argv):
                return argv[i + 1]
            if arg.startswith(flag + "="):
                return arg[len(flag) + 1 :]
    return None


def _default_dataset(config_path: str, config_name: str) -> Optional[str]:
    """
    Return the dataset chosen by the defaults list of a config, following the
    configs it extends (for example `- config`) and `override /dataset: ...` entries.
    """
    dataset = None
    defaults = OmegaConf.load(f"{config_path}/{config_name}.yaml").get("defaults")
    for default in OmegaConf.to_container(defaults) if defaults is not None else []:
        if isinstance(default, str):
            name = default.lstrip("/")
            if default != "_self_" and os.path.exists(f"{config_path}/{name}.yaml"):
                dataset = _default_dataset(config_path, name) or dataset
            continue
        for key, value in default.items():
            group = key.removeprefix("override ").strip().lstrip("/")
            if group == "dataset":
                dataset = value
    return dataset


def unwrap_shortcuts(
    argv: list[str],
    config_path: str,
    config_name: str,
) -> list[str]:
    """
    Unwrap shortcuts by replacing them with commands from corresponding yaml files.
    All shortcuts should be in the form of `@shortcut_name`.
    Example:
    - @name -> unwrap configurations/shortcut/name/base.yaml and configurations/shortcut/name/dataset_name.yaml
    - @DPT/M -> unwrap configurations/shortcut/DPT/M.yaml
    The dataset is the one of the `--config-name` recipe, or of `config_name` if none is given.
    """
    # find the default dataset
    config_name = _config_name_from_argv(argv) or config_name
    dataset = _default_dataset(config_path, config_name)
    # check if dataset is overridden
    for arg in argv:
        if arg.startswith("dataset="):
            dataset = arg.split("=")[1]

    if dataset is None:
        raise ValueError("Dataset name is not provided.")

    new_argv = []
    for arg in argv:
        if arg.startswith("@"):
            shortcut = arg[1:]
            base_path = f"{config_path}/shortcut/{shortcut}/base.yaml"

            if os.path.exists(base_path):
                new_argv += _yaml_to_cli(base_path)
                dataset_path = f"{config_path}/shortcut/{shortcut}/{dataset}.yaml"
                if os.path.exists(dataset_path):
                    new_argv += _yaml_to_cli(dataset_path)
            else:
                default_path = f"{config_path}/shortcut/{shortcut}.yaml"
                if os.path.exists(default_path):
                    new_argv += _yaml_to_cli(default_path)
                else:
                    raise ValueError(f"Shortcut @{shortcut} not found.")
        elif arg.startswith("algorithm/backbone="):
            # this is a workaround to enable overriding the backbone in the command line
            # otherwise, the backbone could be re-overridden by
            # the backbone cfgs in dataset-experiment dependent cfgs
            new_argv += override_backbone(arg[19:], config_path=config_path)
        else:
            new_argv.append(arg)

    return new_argv


def override_backbone(name: str, config_path: Optional[str] = None) -> list[str]:
    """
    Override the backbone with the specified name.
    """
    config_path = config_path or configuration_path()
    return ["algorithm.backbone=null"] + _yaml_to_cli(
        f"{config_path}/algorithm/backbone/{name}.yaml", prefix="algorithm.backbone"
    )

"""Only WAN video training turns off the FlashAttention-3 dispatch."""
import os
import subprocess
import sys

import pytest

_IMPORT_EXPERIMENTS = """
from vera.models.wan.modules import attention
attention.FLASH_ATTN_3_AVAILABLE = True
import vera.main
import vera.training.experiments
assert attention.FLASH_ATTN_3_AVAILABLE is True
"""


def test_importing_the_experiments_leaves_the_attention_flags_unchanged():
    env = {k: v for k, v in os.environ.items() if k != "VERA_ENABLE_FA3"}
    subprocess.run([sys.executable, "-c", _IMPORT_EXPERIMENTS], check=True, env=env)


def _compose_wan_recipe():
    from hydra import compose, initialize_config_module

    with initialize_config_module(config_module="vera.configurations", version_base=None):
        return compose(config_name="config_wan_combined_4env")


@pytest.mark.parametrize("enable_fa3,expected", [(None, False), ("1", True)])
def test_video_generation_experiment_turns_off_flash_attention_3(monkeypatch, enable_fa3, expected):
    from vera.models.wan.modules import attention
    from vera.training.experiments.video_generation import VideoGenerationExperiment

    monkeypatch.setattr(attention, "FLASH_ATTN_3_AVAILABLE", True)
    if enable_fa3 is None:
        monkeypatch.delenv("VERA_ENABLE_FA3", raising=False)
    else:
        monkeypatch.setenv("VERA_ENABLE_FA3", enable_fa3)
    VideoGenerationExperiment(_compose_wan_recipe())
    assert attention.FLASH_ATTN_3_AVAILABLE is expected

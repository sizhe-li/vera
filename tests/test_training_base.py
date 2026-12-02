"""The IDM and the WAN training tasks share one Lightning base class."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vera.training.base import BaseLightningAlgo, BasePytorchAlgo


def test_training_tasks_share_one_lightning_base():
    from vera.training.tasks.wan.base import BasePytorchAlgo as WanBase

    assert WanBase is BaseLightningAlgo
    assert issubclass(BasePytorchAlgo, BaseLightningAlgo)
    assert not issubclass(WanBase, BasePytorchAlgo)


class _Videos(BaseLightningAlgo):
    def training_step(self, *args, **kwargs):
        return None


@pytest.fixture
def logged(monkeypatch):
    import vera.training.base as base

    records = []
    monkeypatch.setattr(
        base.wandb, "Video",
        lambda video, fps, format, caption=None: SimpleNamespace(video=video, caption=caption),
    )
    algo = _Videos(SimpleNamespace(debug=False, lr=1e-3))
    experiment = SimpleNamespace(log=lambda data, step: records.append((data, step)))
    algo._trainer = SimpleNamespace(logger=SimpleNamespace(experiment=experiment), global_step=7)
    return algo, records


def test_log_video_scales_float_and_keeps_uint8(logged):
    algo, records = logged
    algo.log_video("a", torch.full((2, 3, 4, 4), 0.5, dtype=torch.bfloat16))
    algo.log_video("b", torch.full((2, 3, 4, 4), 200, dtype=torch.uint8), caption="c", step=3)
    (first, first_step), (second, second_step) = records
    assert first["a"].video.dtype == np.uint8 and int(first["a"].video.max()) == 127
    assert first_step == 7
    assert int(second["b"].video.max()) == 200 and second["b"].caption == "c"
    assert second_step == 3


def test_log_video_without_wandb_does_nothing(logged):
    algo, records = logged
    algo._trainer = SimpleNamespace(logger=SimpleNamespace(experiment=object()), global_step=0)
    algo.log_video("a", np.zeros((2, 3, 4, 4), dtype=np.uint8))
    assert records == []

"""Run setup in vera.main that does not need Hydra or a W&B account."""
import pytest
from omegaconf import OmegaConf

import vera.main


def _wandb(**values):
    return OmegaConf.create({"entity": "lab", "project": "jacobian-learning", **values})


def test_offline_runs_log_no_model_artifacts():
    kwargs = vera.main._wandb_logger_kwargs(_wandb(mode="offline", log_model="all"))
    assert kwargs["offline"] is True
    assert kwargs["log_model"] is False
    assert "mode" not in kwargs


@pytest.mark.parametrize("configured, expected", [(None, "all"), (True, True), (False, False)])
def test_online_runs_keep_the_configured_log_model(configured, expected):
    values = {"mode": "online"}
    if configured is not None:
        values["log_model"] = configured
    kwargs = vera.main._wandb_logger_kwargs(_wandb(**values))
    assert kwargs["offline"] is False
    assert kwargs["log_model"] == expected
    assert (kwargs["entity"], kwargs["project"]) == ("lab", "jacobian-learning")


def test_logger_setup_opens_no_socket(monkeypatch):
    import socket

    def fail(*args, **kwargs):
        raise AssertionError("no network access expected")

    monkeypatch.setattr(socket, "create_connection", fail)
    assert vera.main._wandb_logger_kwargs(_wandb(mode="online"))["log_model"] == "all"


def _run_cfg(entity, mode="online", **values):
    return OmegaConf.create({"wandb": {"entity": entity, "project": "p", "mode": mode}, **values})


def test_the_shipped_entity_is_the_placeholder():
    cfg = OmegaConf.load(vera.main.Path(vera.main.__file__).parent / "configurations" / "config.yaml")
    assert cfg.wandb.entity == vera.main.PLACEHOLDER_WANDB_ENTITY


@pytest.mark.parametrize("entity", [vera.main.PLACEHOLDER_WANDB_ENTITY, None, ""])
@pytest.mark.parametrize(
    "mode, values",
    [
        ("online", {}),
        ("offline", {"load": "abcd1234"}),
        ("dryrun", {"load": "abcd1234"}),
        ("disabled", {"load": "abcd1234"}),
        ("disabled", {"resume": "abcd1234"}),
    ],
)
def test_a_run_that_needs_wandb_asks_for_an_entity(entity, mode, values):
    with pytest.raises(ValueError, match="must specify wandb entity"):
        vera.main._check_wandb_entity(_run_cfg(entity, mode, **values))


@pytest.mark.parametrize("entity", [vera.main.PLACEHOLDER_WANDB_ENTITY, None])
@pytest.mark.parametrize("mode", ["offline", "dryrun", "disabled"])
@pytest.mark.parametrize("values", [{}, {"load": "ckpts/model.ckpt"}])
def test_runs_that_do_not_log_online_start_without_an_entity(entity, mode, values):
    vera.main._check_wandb_entity(_run_cfg(entity, mode, **values))


@pytest.mark.parametrize("mode", ["online", "offline", "dryrun", "disabled"])
def test_runs_with_an_entity_start(mode):
    vera.main._check_wandb_entity(_run_cfg("lab", mode, load="abcd1234"))

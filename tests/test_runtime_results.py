"""Runner results: every metric in the results dict reaches the display wrapper."""
import importlib

import numpy as np
import pytest

from vera.env_runner import results as results_module
from vera.env_runner.results import RunResults, format_run_results


def _mimicgen_results():
    frames = [np.full((1, 4, 6, 3), t, dtype=np.uint8) for t in range(3)]
    return {
        "demo_returns": [11.0],
        "train_returns": [11.0],
        "eval_returns": np.array([], dtype=np.float32),
        "videos": {"agentview_image": frames, "empty": []},
        "all_videos": [{"agentview_image": frames}],
        "max_rewards": [1.0],
        "max_reward_mean": 1.0,
        "env_successes": [True],
        "task_success_traces": [[False, False, True]],
        "save_dir": "outputs/run",
        "demo_keys": ["demo_0"],
    }


def test_every_metric_is_copied():
    r = format_run_results(_mimicgen_results())
    assert list(r.metrics) == [
        "demo_returns", "train_returns", "eval_returns", "max_rewards", "max_reward_mean",
        "env_successes",
    ]
    assert r.metrics["env_successes"] == [True]
    assert r.save_dir == "outputs/run"


def test_allegro_metrics_and_raw_state_entries():
    raw = {
        "seeds": [3], "env_successes": np.array([False]), "end_reasons": ["timeout"],
        "first_success_steps": [None], "episode_steps": np.array([5]), "goal_threshold": 0.1,
        "videos": {}, "all_videos": [{}], "last_step_index": 4, "last_terminated": np.array([False]),
        "last_truncated": np.array([True]), "last_info": {"x": 1}, "timing_history": {"plan": [0.1]},
        "timing_summary": {"plan": 0.1}, "rgb_renderer": "drake", "save_dir": "outputs/a", "demo_keys": ["k"],
    }
    r = RunResults.from_raw(raw)
    assert list(r.metrics) == [
        "seeds", "env_successes", "end_reasons", "first_success_steps", "episode_steps",
        "goal_threshold", "timing_summary", "rgb_renderer",
    ]


def test_videos_are_stacked_and_padded():
    frames = [np.ones((1, 4, 6, 3), np.uint8), np.ones((4, 5, 3), np.uint8) * 2]
    r = format_run_results({"videos": {"cam": frames, "empty": []}})
    assert set(r.videos) == {"cam"}
    video = r.videos["cam"]
    assert video.shape == (1, 2, 4, 6, 3) and video.dtype == np.uint8
    assert (video[0, 0] == 1).all()
    assert (video[0, 1, :, :5] == 2).all() and (video[0, 1, :, 5] == 0).all()
    with pytest.raises(ValueError, match="Expected video frames"):
        format_run_results({"videos": {"cam": [np.zeros((4, 6))]}})


def test_show_prints_every_metric(capsys, monkeypatch):
    shown = []
    monkeypatch.setattr(results_module.media, "show_videos", lambda arr, **kw: shown.append(arr.shape))
    format_run_results(_mimicgen_results()).show(fps=5, height=32)
    out = capsys.readouterr().out
    assert "  env_successes: [True]" in out
    assert "  save_dir: outputs/run" in out and "task_success_traces" not in out
    assert shown == [(1, 3, 4, 6, 3)]


@pytest.mark.parametrize(
    "module,needs",
    [
        ("vera.env_runner.mimicgen_runner", "mimicgen"),
        ("vera.env_runner.allegro_runner", "gymnasium"),
    ],
)
def test_runner_modules_share_the_results_wrapper(module, needs):
    pytest.importorskip(needs)
    runner = importlib.import_module(module)
    assert runner.format_run_results is format_run_results
    assert runner.RunResults is RunResults

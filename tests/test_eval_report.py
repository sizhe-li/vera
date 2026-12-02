"""Report numbers: k of n, Wilson and start-resampled intervals and the CLI."""
import pytest

from vera.eval import report
from vera.eval.episode_log import EpisodeLog, sampler_seed

SERVER = {"planner": "p", "idm": "i", "tracker_built": None, "sample_steps": 70, "n_action_steps": 3,
          "teacache": None}


def _rows(successes_per_start, repeats):
    rows = []
    for index, successes in enumerate(successes_per_start):
        for repeat in range(repeats):
            ok = repeat < successes
            rows.append({
                "start_id": f"seed_{index}", "start_index": index, "repeat": repeat,
                "sampler_seed": sampler_seed(0, index, repeat), "metric": "coverage",
                "trace": [0.5, 0.97] if ok else [0.5] * 300,
                "outcomes": {"pusht_standard": {"success": ok, "first_step": 2 if ok else None}},
                "steps": 2 if ok else 300, "seconds": 1.0,
            })
    return rows


def _write(path, rows):
    config = {"task": "pusht", "split": "development", "horizon": 300, "seed_base": 0, "server": SERVER}
    log = EpisodeLog(path, config)
    for row in rows:
        log.write({**row, "server": config["server"]})
    return report.read_episodes(path)


def test_k_of_n_uses_the_binomial_standard_error():
    assert report.k_of_n(3, 4) == "3 of 4 (75.0% ± 21.7)"
    assert report.k_of_n(1, 3) == "1 of 3 (33.3% ± 27.2)"
    assert report.k_of_n(0, 20) == "0 of 20 (0.0% ± 0.0)"
    assert report.k_of_n(0, 0) == "0 of 0"


def test_wilson_interval():
    assert report.wilson(10, 50) == pytest.approx((0.1124, 0.3304), abs=1e-4)
    assert report.wilson(0, 20) == pytest.approx((0.0, 0.1611), abs=1e-4)
    assert report.wilson(20, 20) == pytest.approx((0.8389, 1.0), abs=1e-4)


def test_resampling_starts_widens_the_interval_when_repeats_agree():
    rows = _rows([10, 0], repeats=10)
    assert report.per_start(rows, "pusht_standard") == {"seed_0": [10, 10], "seed_1": [0, 10]}
    assert report.start_resampled_interval(rows, "pusht_standard") == (0.0, 1.0)
    low, high = report.wilson(10, 20)
    assert 0.0 < low and high < 1.0


def test_summary_and_cli(tmp_path, capsys):
    rows = _write(tmp_path / "a.jsonl", _rows([3, 1], repeats=4))
    text = "\n".join(report.summarize(rows))
    assert "4 of 8 (50.0% ± 17.7), Wilson 95% 21.5-78.5%" in text
    assert "per start:" in text and "seed_0           3/4" in text

    report.main([str(tmp_path / "a.jsonl"), "--rule", "pusht_standard"])
    out = capsys.readouterr().out
    assert "pusht_standard:" in out and "4 of 8 (50.0% ± 17.7)" in out

    with pytest.raises(ValueError, match="not evaluated"):
        report.summarize(rows, ["pusht_paper_v1"])
    with pytest.raises(ValueError, match="configurations"):
        report.summarize(rows + [{**rows[0], "config_hash": "other"}])

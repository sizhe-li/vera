"""Per-episode log: seed formula, row fields and resume by configuration hash."""
import json

import pytest

from vera.eval.episode_log import (
    SCHEMA_VERSION,
    EpisodeLog,
    config_hash,
    sampler_seed,
    server_metadata,
)

CONFIG = {"task": "pusht", "split": "test", "horizon": 300, "seed_base": 0, "server": {"planner": "p", "idm": "i"}}


def _row(start_id, index, repeat):
    return {
        "start_id": start_id, "start_index": index, "repeat": repeat, "sampler_seed": sampler_seed(0, index, repeat),
        "metric": "coverage", "trace": [0.1, 0.2], "outcomes": {}, "steps": 2, "seconds": 0.1,
    }


def test_sampler_seed_formula():
    assert sampler_seed(0, 0, 0) == 0
    assert sampler_seed(7, 3, 2) == 3009
    assert len({sampler_seed(5, i, r) for i in range(150) for r in range(10)}) == 1500


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": [1, 2]}) == config_hash({"b": [1, 2], "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_server_metadata_keeps_the_keys_that_identify_the_server():
    meta = {"planner": "p", "idm": "i", "tracker_built": None, "sample_steps": 70, "n_action_steps": 3,
            "action_chunk_horizon": 3, "context_frames": 3, "lang_guidance": None, "hist_guidance": None,
            "motion_plan_scale": 30.0, "control_view_keys": None, "lam": 5.0, "action_scale": 8.0,
            "clip_du": 10000.0, "smoothing": 0.0, "weight_flow_thresh": 0.0,
            "teacache": None, "static_context_anneal": False, "deterministic": True,
            "flow_comp": None, "adaptive_gains": False, "hostname": "h", "argv": ["x"]}
    assert server_metadata(meta) == {k: v for k, v in meta.items() if k not in ("hostname", "argv")}
    assert server_metadata({})["planner"] is None


def test_rows_carry_provenance_and_resume_needs_the_same_config(tmp_path):
    path = tmp_path / "runs" / "episodes.jsonl"
    log = EpisodeLog(path, CONFIG)
    log.write(_row("seed_100050", 0, 0))
    log.write(_row("seed_100050", 0, 1))
    assert log.done() == {("seed_100050", 0), ("seed_100050", 1)}

    row = json.loads(path.read_text().splitlines()[0])
    assert row["schema_version"] == SCHEMA_VERSION
    assert row["config_hash"] == config_hash(CONFIG) and row["config"] == CONFIG
    assert {"git_commit", "git_dirty", "sampler_seed", "trace", "outcomes", "steps", "seconds"} <= set(row)

    assert EpisodeLog(path, dict(CONFIG)).done() == {("seed_100050", 0), ("seed_100050", 1)}
    with pytest.raises(ValueError, match="another file"):
        EpisodeLog(path, {**CONFIG, "horizon": 200})

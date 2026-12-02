"""Evaluation start sets: split contents, seeds and the checksum check."""
import shutil

import pytest

from vera.eval import starts


def test_pusht_splits():
    development = starts.load_starts("pusht", "development")
    test = starts.load_starts("pusht", "test")
    paper = starts.load_starts("pusht", "paper")
    assert [s["seed"] for s in development] == list(range(100000, 100050))
    assert [s["seed"] for s in test] == list(range(100050, 100150))
    assert [s["frame_index"] for s in paper] == starts.PUSHT_PAPER_FRAMES
    for split in (development, test, paper):
        assert [s["index"] for s in split] == list(range(len(split)))
        assert all(len(s["state"]) == 5 for s in split)
        assert len({s["id"] for s in split}) == len(split)
    assert max(s["coverage_at_start"] for s in development + test) < starts.PUSHT_REJECT_COVERAGE


def test_mimicgen_splits_hold_states_and_model_sha_only():
    blob = (starts.DATA_DIR / starts.START_FILES["mimicgen"]).read_text()
    assert "/" not in blob and "mujoco" not in blob
    development = starts.load_starts("mimicgen", "development")
    test = starts.load_starts("mimicgen", "test")
    assert [s["seed"] for s in development] == list(range(200000, 200050))
    assert [s["seed"] for s in test] == list(range(200050, 200150))
    assert {len(s["state"]) for s in development + test} == {45}
    assert len({s["model_sha"] for s in development + test}) == 1
    assert starts.load_document("mimicgen")["env_name"] == "Stack_D0"


def test_unknown_split_is_refused():
    with pytest.raises(KeyError, match="paper"):
        starts.load_starts("mimicgen", "paper")


def test_modified_start_file_is_refused(tmp_path, monkeypatch):
    for name in ("SHA256SUMS", starts.START_FILES["pusht"]):
        shutil.copy(starts.DATA_DIR / name, tmp_path / name)
    monkeypatch.setattr(starts, "DATA_DIR", tmp_path)
    assert len(starts.load_starts("pusht", "test")) == 100

    path = tmp_path / starts.START_FILES["pusht"]
    path.write_text(path.read_text().replace('"seed": 100050', '"seed": 100051', 1))
    with pytest.raises(ValueError, match="does not match SHA256SUMS"):
        starts.load_starts("pusht", "test")

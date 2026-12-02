"""Per-episode JSONL records.

Each line is one episode and carries the schema version, the commit of the evaluating
code, the configuration and its hash, so a file can be read on its own. An existing file is
resumed only by a run with the same configuration hash; its finished (start, repeat) pairs
are skipped.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

SCHEMA_VERSION = 1

# Server metadata that identifies what is evaluated; part of every configuration.
SERVER_KEYS = ("planner", "idm", "tracker_built", "sample_steps", "n_action_steps", "action_chunk_horizon",
               "context_frames", "lang_guidance", "hist_guidance", "motion_plan_scale", "control_view_keys",
               "lam", "action_scale", "clip_du", "smoothing", "weight_flow_thresh", "teacache",
               "static_context_anneal", "deterministic", "flow_comp", "adaptive_gains")


def sampler_seed(seed_base: int, start_index: int, repeat: int) -> int:
    """Seed of the server's sampler for one episode."""
    return seed_base + 1000 * start_index + repeat


def server_metadata(meta: dict) -> dict:
    return {key: meta.get(key) for key in SERVER_KEYS}


def config_hash(config: dict) -> str:
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def git_state() -> tuple[str | None, bool | None]:
    """Commit and dirty flag of the checkout this package runs from; None outside a checkout."""
    root = Path(__file__).resolve().parents[2]
    if shutil.which("git") is None:
        return None, None

    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)

    top = git("rev-parse", "--show-toplevel")
    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != root:
        return None, None
    commit = git("rev-parse", "HEAD").stdout.strip()
    dirty = bool(git("status", "--porcelain", "--untracked-files=no").stdout.strip())
    return commit, dirty


class EpisodeLog:
    def __init__(self, path, config: dict):
        self.path = Path(path)
        self.config = config
        self.config_hash = config_hash(config)
        self.git_commit, self.git_dirty = git_state()
        self._done = set()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("config_hash") != self.config_hash:
                    raise ValueError(
                        f"{self.path} holds episodes of configuration {row.get('config_hash')}, "
                        f"not {self.config_hash}; write this run to another file"
                    )
                self._done.add((row["start_id"], row["repeat"]))

    def done(self) -> set[tuple[str, int]]:
        return set(self._done)

    def write(self, row: dict) -> None:
        record = {
            "schema_version": SCHEMA_VERSION,
            "git_commit": self.git_commit,
            "git_dirty": self.git_dirty,
            "config_hash": self.config_hash,
            **row,
            "config": self.config,
        }
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        self._done.add((row["start_id"], row["repeat"]))

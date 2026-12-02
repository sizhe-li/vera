"""Fixed seeded start states for evaluation.

The PushT and MimicGen splits are package data in ``vera/eval/data`` and are checked
against ``SHA256SUMS`` when loaded. ``make_pusht_starts`` and ``make_mimicgen_starts``
rebuild them:

PushT (``pusht_starts.json``)
    development: seeds 100000-100049, test: seeds 100050-100149. Each start is the state
    after the env's seeded reset (gym-pusht draws it from ``np.random.RandomState(seed)``),
    stored so that evaluation resets with ``reset_to_state``. A start whose goal coverage is
    already at least 0.738 is replaced by the next unused seed from 100150 up; no start in
    the shipped file was replaced. ``paper`` holds the 16 start states of the paper's PushT
    protocol (the ``paper_v1`` preset of ``vera.eval.pusht``).

MimicGen stack_d0 (``mimicgen_stack_starts.json``)
    development: seeds 200000-200049, test: seeds 200050-200149. Each start is
    ``np.random.seed(seed)`` followed by ``env.reset()`` with the dataset's env arguments, so
    the task's own placement sampler positions the cubes. The full simulator state is
    stored; resets load it into the environment's own model. A start that already counts as
    a success is replaced by the next unused seed from 200150 up; none was. ``model_sha`` is
    the first 16 hex digits of the sha256 of the model XML on the machine that made the
    file. The XML is not stored because it contains that machine's asset paths.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
START_FILES = {"pusht": "pusht_starts.json", "mimicgen": "mimicgen_stack_starts.json"}
SPLITS = {
    "pusht": ("development", "test", "paper"),
    "mimicgen": ("development", "test"),
}

PUSHT_PAPER_FRAMES = [
    2590, 2849, 6477, 9585, 10622, 11140, 11658, 12176,
    16322, 17099, 18653, 19171, 19949, 23058, 25130, 25389,
]
PUSHT_REJECT_COVERAGE = 0.738


def _checksums() -> dict[str, str]:
    sums = {}
    for line in (DATA_DIR / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        sums[name] = digest
    return sums


def load_document(task: str) -> dict:
    """The whole start file of ``task``, after checking it against SHA256SUMS."""
    name = START_FILES[task]
    blob = (DATA_DIR / name).read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    expected = _checksums()[name]
    if digest != expected:
        raise ValueError(f"{name}: sha256 {digest[:16]} does not match SHA256SUMS ({expected[:16]})")
    return json.loads(blob)


def load_starts(task: str, split: str) -> list[dict]:
    """Starts of one split, in order: dicts with ``id``, ``index`` and ``state`` and/or ``seed``."""
    if split not in SPLITS[task]:
        raise KeyError(f"unknown split {split!r} for {task}; have {SPLITS[task]}")
    starts = []
    for i, start in enumerate(load_document(task)[split]):
        entry = {"index": i, **start}
        if "states" in entry:
            entry["state"] = entry.pop("states")
        starts.append(entry)
    return starts


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_pusht_starts(zarr_path) -> dict:
    """Rebuild ``pusht_starts.json`` from the replay buffer ``pusht_cchi_v7_replay.zarr``."""
    import zarr

    from vera.datasets.core.pusht_zarr import _patch_zarr_v2_codec_bug
    from vera.env_runner.env_wrappers.pusht_env import VeraPushTEnv

    env = VeraPushTEnv(
        obs_type="state", render_mode="rgb_array", visualization_width=252, visualization_height=252,
        observation_width=252, observation_height=252, control_type="velocity", render_action=False,
    )

    def seeded_start(seed):
        obs, _ = env.reset(seed=seed)
        return [float(x) for x in np.asarray(obs, dtype=np.float64)[:5]], float(env._get_coverage())

    def coverage_at(state):
        env.reset(options={"reset_to_state": np.asarray(state, dtype=np.float32)})
        return float(env._get_coverage())

    _patch_zarr_v2_codec_bug()
    replay_states = zarr.open_group(str(zarr_path), mode="r")["data"]["state"]
    paper = []
    for frame in PUSHT_PAPER_FRAMES:
        state = [float(x) for x in np.asarray(replay_states[frame], dtype=np.float64)]
        paper.append({
            "id": f"paper_{frame}", "frame_index": frame, "state": state,
            "coverage_at_start": round(coverage_at(state), 4),
        })

    spare = itertools.count(100150)
    rejected = []

    def draw(seeds):
        starts = []
        for seed in seeds:
            state, coverage = seeded_start(seed)
            while coverage >= PUSHT_REJECT_COVERAGE:
                rejected.append({"seed": seed, "coverage_at_start": round(coverage, 4)})
                seed = next(spare)
                state, coverage = seeded_start(seed)
            starts.append({"id": f"seed_{seed}", "seed": seed, "state": state, "coverage_at_start": round(coverage, 4)})
        return starts

    development = draw(range(100000, 100050))
    test = draw(range(100050, 100150))
    return {
        "version": "v1",
        "env": "VeraPushTEnv(obs_type=state, velocity control, 252 px), reset_to_state",
        "paper_rule_coverage": PUSHT_REJECT_COVERAGE, "usual_rule_coverage": 0.95,
        "paper": paper, "development": development, "test": test, "rejected": rejected,
    }


def make_mimicgen_starts(dataset_path) -> dict:
    """Rebuild ``mimicgen_stack_starts.json`` from the MimicGen ``stack_d0.hdf5`` release file."""
    import mimicgen  # noqa: F401  registers the MimicGen environments
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.file_utils as FileUtils
    import robomimic.utils.obs_utils as ObsUtils

    ObsUtils.initialize_obs_utils_with_obs_specs({"obs": {"low_dim": ["robot0_eef_pos"], "rgb": []}})
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=str(dataset_path))
    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta, render=False, render_offscreen=False, use_image_obs=False,
    )

    def seeded_start(seed):
        np.random.seed(seed)
        env.reset()
        state = env.get_state()
        start = {
            "states": [float(x) for x in np.asarray(state["states"]).ravel()],
            "model_sha": hashlib.sha256(state["model"].encode()).hexdigest()[:16],
        }
        return start, bool(env.is_success()["task"])

    spare = itertools.count(200150)
    rejected = []

    def draw(seeds):
        starts = []
        for seed in seeds:
            start, solved = seeded_start(seed)
            while solved:
                rejected.append(seed)
                seed = next(spare)
                start, solved = seeded_start(seed)
            starts.append({"id": f"seed_{seed}", "seed": seed, **start})
        return starts

    development = draw(range(200000, 200050))
    test = draw(range(200050, 200150))
    return {
        "version": "v1", "task": "stack_d0", "env_name": env_meta["env_name"],
        "env_kwargs": env_meta["env_kwargs"], "dataset_sha256_prefix": file_sha256(dataset_path)[:16],
        "development": development, "test": test, "rejected": rejected,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Rebuild a start file.")
    parser.add_argument("task", choices=sorted(START_FILES))
    parser.add_argument("source", help="pusht_cchi_v7_replay.zarr (pusht) or stack_d0.hdf5 (mimicgen)")
    parser.add_argument("out", help="output JSON file")
    args = parser.parse_args(argv)
    make = make_pusht_starts if args.task == "pusht" else make_mimicgen_starts
    Path(args.out).write_text(json.dumps(make(args.source), indent=1))


if __name__ == "__main__":
    main()

"""MimicGen stack_d0 evaluation against a running policy server.

    python -m vera.eval.mimicgen --server 127.0.0.1:8800 --dataset stack_d0.hdf5 --out mimicgen_test.jsonl
    python -m vera.eval.mimicgen --server 127.0.0.1:8800 --dataset stack_d0.hdf5 \\
        --demos demo_0,demo_1 --out mimicgen_demos.jsonl

The dataset file sets up the environment and its observations. Seeded starts (the default,
``--starts test``) load a stored simulator state into the environment's own model; the env
then takes context_frames - 1 steps with a zero action, which fill the planner's context and
do not count against the horizon. ``--demos`` starts from dataset demonstrations instead:
their first context_frames - 1 recorded states are replayed into the context and the policy
acts from the demonstration's state context_frames - 1, after that many steps of the
demonstrator. These demonstrations may be in the training data of the released planner and
IDM. Success is the env's _check_success() at any step (rule mimicgen_task). See
docs/EVALUATION.md.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

from vera.eval.episode_log import EpisodeLog, sampler_seed, server_metadata
from vera.eval.report import read_episodes, summarize
from vera.eval.rules import RULES
from vera.eval.starts import file_sha256, load_document, load_starts

PROMPT = "A robot arm stacks one block on top of another block"


def demo_key_list(text: str) -> list[str]:
    keys = [key for key in text.split(",") if key]
    for key in keys:
        if not re.fullmatch(r"demo_\d+", key):
            raise argparse.ArgumentTypeError(f"{key!r} is not a demo key such as demo_0")
    return sorted(set(keys), key=lambda key: int(key[len("demo_"):]))


def restore_server_setting(client, key, previous, applied) -> None:
    """Set ``key`` back to the value the server had before this client configured it."""
    if previous is None or previous == applied:
        return
    try:
        client.configure({key: previous})
    except Exception as exc:  # the connection may already be closed
        print(f"could not restore {key}={previous} on the server: {exc}", file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MimicGen stack_d0 evaluation against a running policy server.")
    parser.add_argument("--server", required=True, help="HOST:PORT of a server started with --embodiment mimicgen")
    parser.add_argument("--dataset", required=True, help="the MimicGen stack_d0.hdf5 file")
    starts = parser.add_mutually_exclusive_group()
    starts.add_argument("--starts", choices=["test", "development"], default="test", help="seeded start split")
    starts.add_argument("--demos", type=demo_key_list, default=None,
                        help="comma-separated demo keys; episodes start from these dataset demonstrations")
    parser.add_argument("--repeats", type=int, default=1, help="episodes per start")
    parser.add_argument("--seed-base", type=int, default=0,
                        help="sampler seed of an episode = seed_base + 1000 * start_index + repeat")
    parser.add_argument("--horizon", type=int, default=700, help="policy steps per episode")
    parser.add_argument("--n-action-steps", type=int, default=8,
                        help="executed steps per plan, set on the server before the first episode (default 8, "
                             "the server's default)")
    parser.add_argument("--prompt", default=PROMPT, help="text condition sent with every request")
    parser.add_argument("--render-size", type=int, default=128)
    parser.add_argument("--video-dir", default=None, help="save rollout videos under this directory")
    parser.add_argument("--out", required=True,
                        help="per-episode JSONL file; a file from the same configuration is resumed")
    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    import h5py
    import numpy as np
    import torch

    from vera.eval.remote_policy import RemotePolicy
    from vera.env_runner.mimicgen_runner import MimicgenRunner, MimicgenRunnerCfg
    from vera.server.protocol.websocket_policy_client import WebsocketClientPolicy

    if args.demos:
        with h5py.File(args.dataset, "r") as f:
            missing = [key for key in args.demos if key not in f["data"]]
        if missing:
            parser.error(f"not in {args.dataset}: {', '.join(missing)}")
        starts = [{"id": key, "index": int(key[len("demo_"):])} for key in args.demos]
        split = "demos"
    else:
        starts = load_starts("mimicgen", args.starts)
        split = args.starts

    host, port = args.server.rsplit(":", 1)
    client = WebsocketClientPolicy(host=host, port=int(port))
    meta = client.get_server_metadata()
    previous_steps = meta.get("n_action_steps")
    applied = client.configure({"n_action_steps": args.n_action_steps})["applied"]
    try:
        server = {**server_metadata(meta), "n_action_steps": applied.get("n_action_steps")}
        view_keys = list(meta["view_keys"])
        context_steps = int(meta.get("context_frames", 9)) - 1

        runner_cfg = MimicgenRunnerCfg(
            env_name="mimicgen", dataset_path=args.dataset, render_size=args.render_size, render_obs_key=view_keys,
            num_demos_to_run=1, max_episode_steps=args.horizon,
            save_videos=args.video_dir is not None, save_trajectory=False, save_rrd=False,
            output_dir=args.video_dir or "outputs/mimicgen_eval", use_stored_model=False,
            demo_warmup_steps=context_steps if args.demos else 0,
            settle_reset_steps=0 if args.demos else context_steps,
            log_step_debug=False,
        )
        runner = MimicgenRunner(runner_cfg, device=torch.device("cpu"))
        if not args.demos and runner.env_meta["env_name"] != load_document("mimicgen")["env_name"]:
            sys.exit(f"{args.dataset} is a {runner.env_meta['env_name']} dataset; the seeded starts are for "
                     f"{load_document('mimicgen')['env_name']}")
        policy = RemotePolicy(client, view_keys=view_keys, view_widths=[args.render_size] * len(view_keys),
                              context_frames=context_steps + 1, prompt=args.prompt, verbose=False)
        if args.demos:
            print(f"demo starts: the first {context_steps} recorded states of each demonstration fill the "
                  f"planner's context and the policy acts from state {context_steps}; these demonstrations may "
                  f"be in the training data of the released planner and IDM", flush=True)

        rule = RULES["mimicgen_task"]
        config = {
            "task": "mimicgen", "split": split, "demos": args.demos, "horizon": args.horizon,
            "seed_base": args.seed_base, "rules": [rule.name],
            "context": {"steps": context_steps, "source": "demonstration" if args.demos else "zero-action settle"},
            "client": {
                "render_size": args.render_size, "prompt": args.prompt, "n_action_steps": args.n_action_steps,
                "dataset": Path(args.dataset).name, "dataset_sha256_prefix": file_sha256(args.dataset)[:16],
            },
            "server": server,
        }
        log = EpisodeLog(args.out, config)
        done = log.done()
        for start in starts:
            for repeat in range(args.repeats):
                if (start["id"], repeat) in done:
                    continue
                seed = sampler_seed(args.seed_base, start["index"], repeat)
                if args.demos:
                    options = {"demo_keys": [start["id"]]}
                else:
                    options = {"init_state": {"states": np.asarray(start["state"], dtype=np.float64)}}
                began = time.time()
                out = runner.run(policy, options=options, sampler_seed=seed, run_tag=f"{start['id']}_r{repeat}")
                trace = [int(flag) for flag in out["task_success_traces"][0]]
                outcome = rule.evaluate(trace)
                row = {
                    "task": "mimicgen", "split": split, "server": server,
                    "start_id": start["id"], "start_index": start["index"], "repeat": repeat, "sampler_seed": seed,
                    "metric": "task_success", "trace": trace, "outcomes": {rule.name: outcome},
                    "steps": len(trace), "seconds": round(time.time() - began, 1),
                }
                if args.video_dir is not None:
                    row["video_dir"] = out["save_dir"]
                log.write(row)
                result = f"success at step {outcome['first_step']}" if outcome["success"] else "no success"
                print(f"{start['id']} repeat {repeat}: {result}", flush=True)
        print("\n".join(summarize(read_episodes(args.out))))
    finally:
        restore_server_setting(client, "n_action_steps", previous_steps, applied.get("n_action_steps"))


if __name__ == "__main__":
    main()

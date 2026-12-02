"""PushT evaluation against a running policy server.

    python -m vera.eval.pusht --server 127.0.0.1:8820 --out pusht_test.jsonl
    python -m vera.eval.pusht --server 127.0.0.1:8820 --preset paper_v1 --out pusht_paper_v1.jsonl

Without a preset, each of the 100 seeded test starts is run once and the summary uses the
standard rule. Every PushT rule that fits in the horizon is evaluated on every episode. The env
ends an episode early only when coverage passes the strictest PushT rule (> 0.95), so all
rules are read from the same rollouts. See docs/EVALUATION.md.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

from vera.eval.episode_log import EpisodeLog, sampler_seed, server_metadata
from vera.eval.report import read_episodes, summarize
from vera.eval.rules import RULES, rules_for
from vera.eval.starts import load_starts

RENDER_SIZE = 252

PAPER_V1_DESCRIPTION = "the paper's 16 start states; see docs/PUSHT_REPRODUCTION.md#the-16-start-states"


@dataclass(frozen=True)
class Preset:
    starts: str
    rule: str
    repeats: int
    server: dict  # values the server must report in its metadata
    description: str


PRESETS = {
    "paper_v1": Preset(
        starts="paper", rule="pusht_paper_v1", repeats=10,
        server={"sample_steps": 70, "n_action_steps": 3, "action_chunk_horizon": 3, "motion_plan_scale": 30.0,
                "action_scale": 8.0, "lam": 5.0, "clip_du": 10000.0, "smoothing": 0.0},
        description=PAPER_V1_DESCRIPTION,
    ),
}
DEFAULTS = {"starts": "test", "rule": "pusht_standard", "repeats": 1}


def preset_mismatch(preset: Preset, meta: dict) -> dict:
    """Server settings that differ from the preset's, as {key: (preset value, reported value)}."""
    return {key: (value, meta.get(key)) for key, value in preset.server.items() if meta.get(key) != value}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PushT evaluation against a running policy server.")
    parser.add_argument("--server", required=True, help="HOST:PORT of a server started with --embodiment pusht")
    parser.add_argument("--starts", choices=["test", "development", "paper"], default=None,
                        help="start split (default: test)")
    parser.add_argument("--rule", choices=[rule.name for rule in rules_for("pusht")], default=None,
                        help="rule of the printed summary (default: pusht_standard); every rule is recorded")
    parser.add_argument("--preset", choices=sorted(PRESETS), default=None,
                        help="a named protocol that fixes --starts, --rule, --repeats and the server settings")
    parser.add_argument("--repeats", type=int, default=None, help="episodes per start (default: 1)")
    parser.add_argument("--seed-base", type=int, default=0,
                        help="sampler seed of an episode = seed_base + 1000 * start_index + repeat")
    parser.add_argument("--horizon", type=int, default=300, help="env steps per episode")
    parser.add_argument("--video-dir", default=None, help="save rollout videos under this directory")
    parser.add_argument("--out", required=True,
                        help="per-episode JSONL file; a file from the same configuration is resumed")
    return parser


def resolve(args, parser) -> dict:
    """Starts, summary rule and repeats from the preset, the flags or the defaults."""
    values = dict(DEFAULTS)
    if args.preset is None:
        values.update({key: getattr(args, key) for key in DEFAULTS if getattr(args, key) is not None})
        return values
    preset = PRESETS[args.preset]
    for key in DEFAULTS:
        given = getattr(args, key)
        if given is not None and given != getattr(preset, key):
            parser.error(f"--{key} {given} differs from --preset {args.preset} ({getattr(preset, key)})")
        values[key] = getattr(preset, key)
    return values


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    values = resolve(args, parser)
    rules = rules_for("pusht", args.horizon)
    primary = RULES[values["rule"]]
    if primary not in rules:
        parser.error(f"--horizon {args.horizon} is shorter than the {primary.window} steps of {primary.name}")

    import torch

    from vera.eval.remote_policy import RemotePolicy
    from vera.env_runner.pusht_runner import PushTRunner, PushtRunnerCfg
    from vera.server.protocol.websocket_policy_client import WebsocketClientPolicy

    host, port = args.server.rsplit(":", 1)
    client = WebsocketClientPolicy(host=host, port=int(port))
    meta = client.get_server_metadata()
    if args.preset:
        preset = PRESETS[args.preset]
        mismatch = preset_mismatch(preset, meta)
        if mismatch:
            reported = {key: meta.get(key) for key in preset.server}
            sys.exit(f"--preset {args.preset} needs a server with {preset.server}; this server reports "
                     f"{reported}, which differs in {sorted(mismatch)} (see docs/EVALUATION.md)")
        print(f"preset {args.preset}: {preset.description}", flush=True)

    terminate_at = max(rule.threshold for rule in rules_for("pusht"))
    runner_cfg = PushtRunnerCfg(
        env_name="pusht", num_env_train=1, num_env_eval=0, max_episode_steps=args.horizon,
        success_threshold=terminate_at, save_videos=args.video_dir is not None, save_trajectory=False,
        save_rrd=False, output_dir=args.video_dir or "outputs/pusht_eval", log_step_debug=False,
    )
    runner = PushTRunner(runner_cfg, device=torch.device("cpu"))
    view_keys = list(meta["view_keys"])
    policy = RemotePolicy(client, view_keys=view_keys, view_widths=[RENDER_SIZE] * len(view_keys),
                          context_frames=int(meta.get("context_frames", 9)), verbose=False)

    config = {
        "task": "pusht", "split": values["starts"], "preset": args.preset, "horizon": args.horizon,
        "seed_base": args.seed_base, "rules": [rule.name for rule in rules], "terminate_at": terminate_at,
        "client": {"actions_vel_scale": runner_cfg.actions_vel_scale, "render_size": RENDER_SIZE},
        "server": server_metadata(meta),
    }
    log = EpisodeLog(args.out, config)
    done = log.done()
    for start in load_starts("pusht", values["starts"]):
        for repeat in range(values["repeats"]):
            if (start["id"], repeat) in done:
                continue
            seed = sampler_seed(args.seed_base, start["index"], repeat)
            began = time.time()
            out = runner.run(policy, starts=[start["state"]], sampler_seed=seed, run_tag=f"{start['id']}_r{repeat}")
            trace = out["coverage"][0]
            outcomes = {rule.name: rule.evaluate(trace) for rule in rules}
            row = {
                "task": "pusht", "split": values["starts"], "server": config["server"],
                "start_id": start["id"], "start_index": start["index"], "repeat": repeat, "sampler_seed": seed,
                "metric": "coverage", "trace": trace, "outcomes": outcomes,
                "steps": len(trace), "seconds": round(time.time() - began, 1),
            }
            if args.video_dir is not None:
                row["video_dir"] = out["save_dir"]
            log.write(row)
            outcome = outcomes[primary.name]
            result = f"success at step {outcome['first_step']}" if outcome["success"] else "no success"
            print(f"{start['id']} repeat {repeat}: max coverage {max(trace):.3f}, {primary.name} {result}",
                  flush=True)
    print("\n".join(summarize(read_episodes(args.out), [primary.name])))


if __name__ == "__main__":
    main()

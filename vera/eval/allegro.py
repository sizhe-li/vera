"""Allegro cube rotation evaluation against a running policy server.

    python -m vera.eval.allegro --server 127.0.0.1:8001 --direction clockwise \\
        --prompt TEXT --seeds FIRST:STOP --horizon STEPS --out allegro.jsonl

Each start is an env seed from --seeds, from which the env draws the cube's start and goal; for
a given seed the start is the same in both directions. Success is the env's
has_reached_goal at the first termination of the episode (rule allegro_goal); an episode also
ends at the horizon or when the cube leaves its bounds. The Allegro-Sim environment is the
package in allegro_env/, installed with `pip install -e ./allegro_env`; the client uses its
env config for the direction unless --env-config names another file. See docs/ALLEGRO.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from vera.eval.episode_log import EpisodeLog, sampler_seed, server_metadata
from vera.eval.report import read_episodes, summarize
from vera.eval.rules import RULES
from vera.eval.starts import file_sha256


def parse_seeds(text: str) -> range:
    """``FIRST:STOP`` as ``range(FIRST, STOP)``."""
    first, sep, stop = text.partition(":")
    if not sep or not first.strip() or not stop.strip():
        raise argparse.ArgumentTypeError(f"expected FIRST:STOP, got {text!r}")
    seeds = range(int(first), int(stop))
    if not seeds:
        raise argparse.ArgumentTypeError(f"no seeds in {text!r}")
    return seeds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Allegro cube rotation evaluation against a running policy server.")
    parser.add_argument("--server", required=True, help="HOST:PORT of a server started with --embodiment allegro")
    parser.add_argument("--direction", required=True, choices=["clockwise", "counterclockwise"])
    parser.add_argument("--env-config", default=None,
                        help="env config file for --direction; default: the one of the environment package "
                             "(docs/ALLEGRO.md)")
    parser.add_argument("--seeds", type=parse_seeds, required=True,
                        help="env seeds as FIRST:STOP, that is FIRST to STOP - 1")
    parser.add_argument("--horizon", type=int, required=True, help="env steps per episode")
    parser.add_argument("--repeats", type=int, default=1, help="episodes per start")
    parser.add_argument("--seed-base", type=int, default=0,
                        help="sampler seed of an episode = seed_base + 1000 * start_index + repeat")
    parser.add_argument("--prompt", required=True,
                        help="text condition sent with every request, the one for --direction; a server "
                             "keeps the last prompt it was sent")
    parser.add_argument("--out", required=True,
                        help="per-episode JSONL file; a file from the same configuration is resumed")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)

    from vera.eval.remote_policy import RemotePolicy
    from vera.env_runner.allegro_runner import AllegroRunner, AllegroRunnerCfg
    from vera.env_runner.base_runner import BaseRunner
    from vera.server.protocol.websocket_policy_client import WebsocketClientPolicy

    host, port = args.server.rsplit(":", 1)
    client = WebsocketClientPolicy(host=host, port=int(port))
    meta = client.get_server_metadata()
    server = server_metadata(meta)
    policy = RemotePolicy(client, view_keys=list(meta["view_keys"]), view_widths=list(meta.get("view_widths") or []),
                          context_frames=int(meta.get("context_frames", 9)), prompt=args.prompt, verbose=False)
    runner = AllegroRunner(AllegroRunnerCfg(
        env_name="allegro", direction=args.direction,
        env_configs={args.direction: args.env_config} if args.env_config else None))
    env_config = args.env_config or runner.env_configs[args.direction]

    rule = RULES["allegro_goal"]
    client_settings = {
        "prompt": args.prompt, "env_config": Path(env_config).name,
        "env_config_sha256_prefix": file_sha256(env_config)[:16],
    }
    split = f"env seeds {args.seeds.start}-{args.seeds.stop - 1}"
    config = {
        "task": "allegro", "split": split, "direction": args.direction, "horizon": args.horizon,
        "seed_base": args.seed_base, "rules": [rule.name], "client": client_settings, "server": server,
    }
    log = EpisodeLog(args.out, config)
    done = log.done()
    starts = [{"id": f"seed_{seed}", "index": i, "seed": seed} for i, seed in enumerate(args.seeds)]
    for start in starts:
        for repeat in range(args.repeats):
            if (start["id"], repeat) in done:
                continue
            seed = sampler_seed(args.seed_base, start["index"], repeat)
            result = runner.run_episode(policy, seed=start["seed"], horizon=args.horizon, direction=args.direction,
                                        sampler_seed=seed)
            outcome = {"success": bool(result["success"]), "first_step": result["first_success_step"]}
            log.write({
                "task": "allegro", "split": split, "server": server,
                "start_id": start["id"], "start_index": start["index"], "repeat": repeat, "sampler_seed": seed,
                "env_seed": start["seed"], "metric": "has_reached_goal", "trace": None, "outcomes": {rule.name: outcome},
                "end_reason": result["end_reason"], "steps": result["steps"], "seconds": round(result["seconds"], 1),
                "start": BaseRunner._to_jsonable(result["start"]), "goal": BaseRunner._to_jsonable(result["goal"]),
                "goal_threshold": result["goal_threshold"], "rgb_renderer": result["rgb_renderer"],
            })
            print(f"{start['id']} repeat {repeat}: {result['end_reason']} after {result['steps']} steps", flush=True)
    print("\n".join(summarize(read_episodes(args.out))))


if __name__ == "__main__":
    main()

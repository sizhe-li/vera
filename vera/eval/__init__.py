"""Closed-loop evaluation of a running policy server in simulation.

- ``vera.eval.starts``: the fixed start sets (development, test) and their generators.
- ``vera.eval.rules``: the named success rules.
- ``vera.eval.episode_log``: one JSONL row per episode, resumable by configuration hash.
- ``vera.eval.report``: k of n with standard error, Wilson and start-resampled intervals.
- ``vera.eval.remote_policy``: ``RemotePolicy``, the env runners' policy that calls a policy server.
- ``python -m vera.eval.pusht``, ``python -m vera.eval.mimicgen``, ``python -m vera.eval.allegro``:
  the per-benchmark clients; ``python -m vera.eval.report`` summarizes their files.

See docs/EVALUATION.md.
"""

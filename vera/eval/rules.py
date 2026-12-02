"""Named success rules.

A rule reads the per-step trace of one episode, the task's metric after each env step
(step 1 is the state after the first action), and returns
``{"success": bool, "first_step": int | None}``. Success is latched: the episode counts as
a success from the first step that passes the test.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Rule:
    name: str
    task: str
    description: str
    threshold: float | None = None   # None: the trace holds pass/fail flags
    strict: bool = False             # value > threshold instead of value >= threshold
    window: int | None = None        # only the first `window` steps count; None: the whole episode

    def passes(self, value) -> bool:
        if self.threshold is None:
            return bool(value)
        return value > self.threshold if self.strict else value >= self.threshold

    def evaluate(self, trace: Sequence) -> dict:
        steps = trace if self.window is None else trace[: self.window]
        for step, value in enumerate(steps, start=1):
            if self.passes(value):
                return {"success": True, "first_step": step}
        return {"success": False, "first_step": None}


RULES = {
    rule.name: rule
    for rule in (
        Rule(
            "pusht_standard", "pusht",
            "goal coverage > 0.95 within 300 steps (the success test of gym-pusht)",
            threshold=0.95, strict=True, window=300,
        ),
        Rule(
            "pusht_paper_v1", "pusht",
            "goal coverage >= 0.738 within 200 steps: max_reward >= 0.9 with the env reward "
            "normalized by 0.82, the rule of the paper's PushT number",
            threshold=0.738, window=200,
        ),
        Rule(
            "mimicgen_task", "mimicgen",
            "the env's _check_success() at any step of the episode",
        ),
        Rule(
            "allegro_goal", "allegro",
            "the env's has_reached_goal at the first termination of the episode",
        ),
    )
}


def rules_for(task: str, horizon: int | None = None) -> list[Rule]:
    """The rules of ``task`` that a rollout of ``horizon`` steps can decide."""
    return [
        rule for rule in RULES.values()
        if rule.task == task and (rule.window is None or horizon is None or rule.window <= horizon)
    ]

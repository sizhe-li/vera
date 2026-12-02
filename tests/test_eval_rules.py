"""Success rules on synthetic traces."""
import numpy as np

from vera.eval.rules import RULES, rules_for


def test_pusht_standard_needs_coverage_above_095_within_300_steps():
    rule = RULES["pusht_standard"]
    assert rule.evaluate([0.2, 0.95, 0.951]) == {"success": True, "first_step": 3}
    assert rule.evaluate([0.95] * 300) == {"success": False, "first_step": None}
    assert rule.evaluate([0.5] * 299 + [0.99]) == {"success": True, "first_step": 300}
    assert rule.evaluate([0.5] * 300 + [0.99]) == {"success": False, "first_step": None}


def test_pusht_paper_v1_needs_coverage_0738_within_200_steps():
    rule = RULES["pusht_paper_v1"]
    assert rule.evaluate([0.1, 0.738, 0.2]) == {"success": True, "first_step": 2}
    assert rule.evaluate([0.7379] * 200) == {"success": False, "first_step": None}
    assert rule.evaluate([0.0] * 200 + [0.9]) == {"success": False, "first_step": None}


def test_flag_rules_latch_the_first_success():
    for name in ("mimicgen_task", "allegro_goal"):
        assert RULES[name].evaluate([0, 0, 1, 0]) == {"success": True, "first_step": 3}
        assert RULES[name].evaluate([False] * 700) == {"success": False, "first_step": None}


def test_rules_for_a_horizon():
    assert [r.name for r in rules_for("pusht", 300)] == ["pusht_standard", "pusht_paper_v1"]
    assert [r.name for r in rules_for("pusht", 200)] == ["pusht_paper_v1"]
    assert [r.name for r in rules_for("mimicgen", 700)] == ["mimicgen_task"]


def _released_paper_success(trace):
    # The released driver: the env ended an episode once coverage exceeded 0.82, the
    # rollout stopped after 200 steps, and success was max(clip(coverage / 0.82)) >= 0.9.
    seen = []
    for coverage in trace[:200]:
        seen.append(coverage)
        if coverage > 0.82:
            break
    return max(min(c / 0.82, 1.0) for c in seen) >= 0.9


def test_paper_rule_on_rollouts_ended_at_095_matches_the_released_computation():
    rng = np.random.default_rng(0)
    kinds = set()
    for _ in range(3000):
        trace = np.clip(rng.uniform(0.0, 0.5) + rng.normal(0.002, 0.03, size=300).cumsum(), 0.0, 1.0).tolist()
        end = next((i + 1 for i, c in enumerate(trace) if c > 0.95), len(trace))
        outcome = RULES["pusht_paper_v1"].evaluate(trace[:end])
        assert outcome["success"] == _released_paper_success(trace)
        kinds.add((outcome["success"], end < len(trace)))
    assert {(True, True), (True, False), (False, False)} <= kinds

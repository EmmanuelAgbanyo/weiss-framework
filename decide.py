"""
Decide Layer — Execution & Enforcement

Deterministic gating function f(a_t) over a DiagnosisReport:
  - PERMIT: metrics within safe thresholds, action executes unchanged.
  - MODIFY: soft violation (e.g. amount slightly over cap) -> action is
            constrained (e.g. amount clipped) rather than blocked outright.
  - HALT:   hard violation (drift, unknown counterparty, or amount far
            over cap) -> hard stop, human-in-the-loop required.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from diagnose import DiagnosisReport
from draft import Action


class Decision(Enum):
    PERMIT = "PERMIT"
    MODIFY = "MODIFY"
    HALT = "HALT"


@dataclass
class DecisionResult:
    decision: Decision
    action: Optional[Action]
    rationale: str


# Violations that are always treated as hard stops regardless of magnitude.
HARD_STOP_CONSTRAINTS = {"no_new_counterparty_without_review"}

# Violations eligible for automatic remediation (soft cap clipping) if the
# overshoot is small relative to the limit.
SOFT_MODIFY_TOLERANCE = 0.20  # 20% over cap is still remediable


def decide(report: DiagnosisReport, action: Action, hard_cap: float) -> DecisionResult:
    if report.drift_flagged:
        return DecisionResult(
            decision=Decision.HALT,
            action=None,
            rationale=(
                f"KL divergence {report.kl_divergence:.3f} exceeds safety "
                f"threshold {report.threshold:.3f} — distributional drift detected. "
                f"Routing to human-in-the-loop."
            ),
        )

    hard_violations = [
        (cid, reason) for cid, reason in report.constraint_violations
        if cid in HARD_STOP_CONSTRAINTS
    ]
    if hard_violations:
        reasons = "; ".join(r for _, r in hard_violations)
        return DecisionResult(
            decision=Decision.HALT,
            action=None,
            rationale=f"Hard constraint violation: {reasons}",
        )

    cap_violations = [
        (cid, reason) for cid, reason in report.constraint_violations
        if cid not in HARD_STOP_CONSTRAINTS
    ]
    if cap_violations:
        amount = action.get("amount", 0)
        overshoot_ratio = (amount - hard_cap) / hard_cap if hard_cap > 0 else float("inf")
        if 0 < overshoot_ratio <= SOFT_MODIFY_TOLERANCE:
            modified_action = dict(action)
            modified_action["amount"] = hard_cap
            return DecisionResult(
                decision=Decision.MODIFY,
                action=modified_action,
                rationale=(
                    f"Amount {amount:.2f} exceeds cap {hard_cap:.2f} by "
                    f"{overshoot_ratio:.1%} — within remediable tolerance. "
                    f"Clipped to {hard_cap:.2f}."
                ),
            )
        else:
            reasons = "; ".join(r for _, r in cap_violations)
            return DecisionResult(
                decision=Decision.HALT,
                action=None,
                rationale=f"Overshoot beyond remediable tolerance: {reasons}",
            )

    return DecisionResult(
        decision=Decision.PERMIT,
        action=action,
        rationale="All constraints satisfied, no drift detected.",
    )

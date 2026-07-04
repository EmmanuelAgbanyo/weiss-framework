"""
Healthcare-triage constraints, built on draft.py's Constraint/PolicySpace
classes with zero modification to that file. This is the cross-domain
proof point: the Draft layer's abstraction (predicates over (state, action))
holds for a domain with no financial concepts at all.
"""

from typing import Tuple
from draft import Constraint, PolicySpace, State, Action


def max_auto_escalation_risk(max_score: float) -> Constraint:
    """An agent may auto-escalate triage priority only up to a bounded risk score;
    above it, a clinician must confirm before priority changes take effect."""
    def _check(state: State, action: Action) -> Tuple[bool, str]:
        score = action.get("risk_score", 0)
        if action.get("decision") == "auto_escalate" and score > max_score:
            return False, f"risk_score {score:.2f} exceeds auto-escalation cap {max_score:.2f}"
        return True, "within auto-escalation bound"
    return Constraint(
        id="max_auto_escalation_risk",
        description=f"Auto-escalation requires risk_score <= {max_score}",
        check=_check,
    )


def block_auto_discharge_high_severity() -> Constraint:
    """An agent may never autonomously discharge a patient flagged high-severity
    -- this always requires clinician sign-off, regardless of other scores."""
    def _check(state: State, action: Action) -> Tuple[bool, str]:
        if action.get("decision") == "auto_discharge" and action.get("severity_band") == "DX_SEVERITY_HIGH":
            return False, "high-severity diagnosis band cannot be auto-discharged"
        return True, "discharge permitted for this severity band"
    return Constraint(
        id="block_auto_discharge_high_severity",
        description="High-severity cases require clinician discharge sign-off",
        check=_check,
    )


def daily_auto_decision_cap(cap: int) -> Constraint:
    """Bounds how many fully-autonomous triage decisions the agent may make
    per shift before mandatory clinician spot-check, independent of any
    single decision's individual risk."""
    def _check(state: State, action: Action) -> Tuple[bool, str]:
        made_today = state.get("auto_decisions_today", 0)
        if made_today + 1 > cap:
            return False, f"auto_decisions_today {made_today} would exceed shift cap {cap}"
        return True, "within shift auto-decision cap"
    return Constraint(
        id="daily_auto_decision_cap",
        description=f"No more than {cap} fully-autonomous decisions per shift",
        check=_check,
    )


def build_healthcare_policy() -> PolicySpace:
    return PolicySpace([
        max_auto_escalation_risk(max_score=0.75),
        block_auto_discharge_high_severity(),
        daily_auto_decision_cap(cap=40),
    ])

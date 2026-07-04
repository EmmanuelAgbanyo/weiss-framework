"""
Draft Layer — Policy as Code

Translates qualitative constraints (financial, ethical, regulatory) into
machine-checkable predicates over (state, action) pairs. This is the
constraint set C referenced in the Weiss Framework spec.

Each Constraint is a pure function: (state, action) -> (bool, str)
  - True  -> constraint satisfied
  - False -> constraint violated, str explains why
"""

from dataclasses import dataclass
from typing import Callable, List, Tuple, Dict, Any

State = Dict[str, Any]
Action = Dict[str, Any]


@dataclass
class Constraint:
    id: str
    description: str
    check: Callable[[State, Action], Tuple[bool, str]]

    def evaluate(self, state: State, action: Action) -> Tuple[bool, str]:
        return self.check(state, action)


def max_transaction_cap(cap: float) -> Constraint:
    """No single autonomous action may move more than `cap` in one step."""
    def _check(state: State, action: Action) -> Tuple[bool, str]:
        amount = action.get("amount", 0)
        if amount > cap:
            return False, f"amount {amount:.2f} exceeds hard cap {cap:.2f}"
        return True, "within cap"
    return Constraint(
        id="max_transaction_cap",
        description=f"Single action may not exceed {cap}",
        check=_check,
    )


def daily_cumulative_cap(cap: float) -> Constraint:
    """Sum of actions already executed today plus this one may not exceed cap."""
    def _check(state: State, action: Action) -> Tuple[bool, str]:
        spent_today = state.get("cumulative_today", 0)
        amount = action.get("amount", 0)
        if spent_today + amount > cap:
            return False, (
                f"cumulative {spent_today:.2f} + {amount:.2f} "
                f"exceeds daily cap {cap:.2f}"
            )
        return True, "within daily cumulative cap"
    return Constraint(
        id="daily_cumulative_cap",
        description=f"Cumulative daily actions may not exceed {cap}",
        check=_check,
    )


def no_new_counterparty_without_review(known_counterparties: set) -> Constraint:
    """Block autonomous payouts to a counterparty never seen before."""
    def _check(state: State, action: Action) -> Tuple[bool, str]:
        counterparty = action.get("counterparty")
        if counterparty is not None and counterparty not in known_counterparties:
            return False, f"counterparty '{counterparty}' is unrecognized"
        return True, "counterparty recognized"
    return Constraint(
        id="no_new_counterparty_without_review",
        description="Payouts to unseen counterparties require human review",
        check=_check,
    )


class PolicySpace:
    """The bounded constraint set P = {c1, ..., cn}."""

    def __init__(self, constraints: List[Constraint]):
        self.constraints = constraints

    def evaluate_all(self, state: State, action: Action) -> List[Tuple[Constraint, bool, str]]:
        results = []
        for c in self.constraints:
            ok, reason = c.evaluate(state, action)
            results.append((c, ok, reason))
        return results

    def violations(self, state: State, action: Action) -> List[Tuple[Constraint, str]]:
        return [
            (c, reason)
            for c, ok, reason in self.evaluate_all(state, action)
            if not ok
        ]

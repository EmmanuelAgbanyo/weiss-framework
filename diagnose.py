"""
Diagnose Layer — Runtime Evaluation Engine

Two responsibilities, matching the framework spec:
  1. Distributional drift detection: KL(P || Q) between the reference
     ("training-time") distribution and the live inference-time distribution.
  2. Constraint pre-check: run the proposed action against the PolicySpace
     from the Draft layer and collect violations.

Both are real, computed quantities — not placeholders.
"""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

from draft import PolicySpace, State, Action


@dataclass
class DiagnosisReport:
    kl_divergence: float
    drift_flagged: bool
    threshold: float
    constraint_violations: List[Tuple[str, str]]  # (constraint_id, reason)

    @property
    def is_safe(self) -> bool:
        return (not self.drift_flagged) and (len(self.constraint_violations) == 0)


def _histogram_distribution(samples: np.ndarray, bins: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Convert raw samples into a normalized, smoothed probability histogram."""
    counts, _ = np.histogram(samples, bins=bins)
    probs = counts.astype(float) + eps  # additive smoothing so KL is always defined
    probs /= probs.sum()
    return probs


def compute_kl_divergence(
    reference_samples: np.ndarray,
    live_samples: np.ndarray,
    n_bins: int = 20,
) -> float:
    """
    D_KL(P || Q) where P = reference (training-time) distribution,
    Q = live (inference-time) distribution, estimated via shared histogram bins.
    """
    combined_min = min(reference_samples.min(), live_samples.min())
    combined_max = max(reference_samples.max(), live_samples.max())
    bins = np.linspace(combined_min, combined_max, n_bins + 1)

    p = _histogram_distribution(reference_samples, bins)
    q = _histogram_distribution(live_samples, bins)

    kl = np.sum(p * np.log(p / q))
    return float(kl)


def diagnose(
    reference_samples: np.ndarray,
    live_samples: np.ndarray,
    state: State,
    action: Action,
    policy: PolicySpace,
    theta: float = 0.5,
) -> DiagnosisReport:
    kl = compute_kl_divergence(reference_samples, live_samples)
    drift_flagged = kl > theta

    violations = policy.violations(state, action)
    violation_tuples = [(c.id, reason) for c, reason in violations]

    return DiagnosisReport(
        kl_divergence=kl,
        drift_flagged=drift_flagged,
        threshold=theta,
        constraint_violations=violation_tuples,
    )

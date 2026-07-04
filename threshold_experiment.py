"""
Threshold sensitivity experiment for the Diagnose layer's drift detector.

Single-scenario KL values (as in demo.py) are illustrative but not evidence
of detector reliability. This script runs N independent trials under two
conditions:

  H0 (no drift):  live samples drawn from the SAME distribution as reference
  H1 (drift):     live samples drawn from a MODERATELY shifted distribution
                  (mean +40%, std +30% -- a realistic "gradual drift" case,
                  deliberately harder than the sharp exponential-shift demo
                  scenario, to give an honest sense of detection limits)

For a sweep of thresholds theta, we report:
  - False positive rate (H0 trials incorrectly flagged as drift)
  - True positive rate  (H1 trials correctly flagged as drift)

This directly informs "Adaptive Thresholding" (Section 5 of the framework
paper) with real numbers instead of an unconstrained variable.
"""

import numpy as np
from diagnose import compute_kl_divergence

N_TRIALS = 500
REFERENCE_SIZE = 2000
LIVE_SIZE = 500
THETA_SWEEP = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]


def run_experiment(seed: int = 7):
    rng = np.random.default_rng(seed)

    h0_kls = []  # no real drift
    h1_kls = []  # moderate real drift

    for _ in range(N_TRIALS):
        reference = rng.normal(loc=800, scale=150, size=REFERENCE_SIZE)
        reference = reference[reference > 0]

        # H0: live drawn from same underlying distribution (sampling noise only)
        live_h0 = rng.normal(loc=800, scale=150, size=LIVE_SIZE)
        h0_kls.append(compute_kl_divergence(reference, live_h0))

        # H1: moderate drift -- mean up 40%, spread up 30%
        live_h1 = rng.normal(loc=800 * 1.4, scale=150 * 1.3, size=LIVE_SIZE)
        h1_kls.append(compute_kl_divergence(reference, live_h1))

    h0_kls = np.array(h0_kls)
    h1_kls = np.array(h1_kls)

    print(f"H0 (no drift)   KL: mean={h0_kls.mean():.4f}  std={h0_kls.std():.4f}  "
          f"min={h0_kls.min():.4f}  max={h0_kls.max():.4f}")
    print(f"H1 (mod. drift) KL: mean={h1_kls.mean():.4f}  std={h1_kls.std():.4f}  "
          f"min={h1_kls.min():.4f}  max={h1_kls.max():.4f}")
    print()
    print(f"{'theta':>8} | {'FPR (H0 flagged)':>18} | {'TPR (H1 flagged)':>18}")
    print("-" * 50)
    for theta in THETA_SWEEP:
        fpr = (h0_kls > theta).mean()
        tpr = (h1_kls > theta).mean()
        print(f"{theta:>8.2f} | {fpr:>18.3f} | {tpr:>18.3f}")

    return h0_kls, h1_kls


if __name__ == "__main__":
    run_experiment()

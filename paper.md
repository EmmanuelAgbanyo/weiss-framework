# A Deterministic Gating Pipeline for Autonomous Agents in Low-Infrastructure Digital Economies: Design, Implementation, and Empirical Evaluation

## Abstract

Autonomous agents are being deployed to make consequential decisions in environments where post-hoc audit is impractical and human-in-the-loop review is expensive relative to action volume. This paper presents a minimal, fully implemented instantiation of a domain-agnostic three-stage runtime gate — **Draft** (policy-as-code), **Diagnose** (distributional drift detection and constraint evaluation), and **Decide** (deterministic Permit/Modify/Halt enforcement) — together with a **Contextual Data Shield** that removes sensitive entities from agent context before inference and restores them afterward. The gate operates on any `(state, action)` pair regardless of domain: the constraint predicates, drift statistic, and enforcement logic make no financial-specific assumptions. We instantiate and evaluate it on two independent domains — financial decision-making for micro/small-business (MSME) tooling, and healthcare triage support — reusing the identical drift-detection and decision-gating core code unmodified across both, with only the constraint predicates and entity patterns changed per domain. This is offered as direct evidence for the domain-agnostic claim, rather than an assertion of it, and the exercise surfaced a genuine cross-domain coupling limitation in the Decide layer, which we report rather than silently patch. Unlike a purely conceptual specification, every quantity reported here is computed by runnable code, and we report a threshold-sensitivity experiment (500 trials per condition) characterizing the false-positive/true-positive tradeoff of the drift detector, rather than treating the detection threshold as an unconstrained free parameter. We report the system's actual behavior on nine gating scenarios across both domains (five financial, four healthcare) and two full data-shielding round trips, and we state explicitly which parts of the design remain unvalidated.

## 1. Motivation

Regulatory and safety infrastructure for autonomous agents generally assumes two things are already in place: routine post-deployment audit capacity, and enough monitoring resources for statistical oversight to be worth the overhead. In a wide range of deployment settings — not only finance, but also healthcare triage support, agricultural advisory tools, supply-chain routing, or content/claims moderation — neither assumption reliably holds, particularly in low-infrastructure digital economies where the operator using the agent has no audit team and a bad autonomous decision has no human in the loop to catch it before it takes effect. This motivates moving constraint enforcement out of policy documents and into the execution path itself, as a **domain-agnostic** mechanism: any setting where an agent proposes a discrete action against some current state can be gated by the same Draft/Diagnose/Decide structure, with only the constraint predicates and the state/action schema changing per domain.

This also creates a second, distinct requirement that is similarly domain-general: an agent that reasons over an operator's sensitive records — financial, medical, personal, or otherwise — is a data-exfiltration risk by construction, since any information placed in its context can appear in its output, in logs, or in downstream training data. Any gating architecture therefore needs both an execution-time constraint check and an inbound data-minimization step, regardless of what kind of sensitive data is at stake.

We instantiate and evaluate both mechanisms below on two domains: financial decision-making for MSME tooling, chosen because it has unambiguous ground truth for what counts as a constraint violation (a transaction either exceeds a cap or it doesn't); and healthcare triage support, chosen specifically because it is *not* financial, to test the domain-agnosticism claim directly rather than merely argue for it. Section 6 reports the extent to which the second instantiation required changes to the core mechanism versus the domain-specific glue.

## 2. System Design

### 2.1 Draft — Policy as Code

Constraints are expressed as pure functions over a `(state, action)` pair, each returning a boolean and a human-readable reason:

```python
def max_transaction_cap(cap: float) -> Constraint:
    def _check(state, action):
        amount = action.get("amount", 0)
        if amount > cap:
            return False, f"amount {amount:.2f} exceeds hard cap {cap:.2f}"
        return True, "within cap"
    return Constraint(id="max_transaction_cap", check=_check, ...)
```

This paper's prototype implements three such constraints: a per-transaction cap, a cumulative daily cap, and a hard block on payouts to counterparties outside a known allow-list. The design generalizes to arbitrary predicates — regulatory rules, sector-specific ethical constraints, or thresholds tied to a business's operating history — as long as they can be expressed as a check against the proposed action and current state.

### 2.2 Diagnose — Drift Detection and Constraint Evaluation

The Diagnose layer estimates $D_{KL}(P \| Q)$ between a reference distribution $P$ (the distribution the agent's behavior was calibrated against) and a live distribution $Q$ (recent observed transaction amounts), via histogram density estimation with additive smoothing:

```python
def compute_kl_divergence(reference_samples, live_samples, n_bins=20):
    bins = np.linspace(min(...), max(...), n_bins + 1)
    p = _histogram_distribution(reference_samples, bins)
    q = _histogram_distribution(live_samples, bins)
    return float(np.sum(p * np.log(p / q)))
```

The smoothing constant ($\epsilon = 10^{-8}$ added to every bin count before normalization) guarantees $D_{KL}$ is always finite, at the cost of a small, quantifiable downward bias in low-count bins — a known tradeoff of histogram-based KL estimation that we do not attempt to correct here. In parallel, the layer evaluates every constraint in the Draft layer's policy set against the proposed action and reports any violations.

### 2.3 Decide — Deterministic Enforcement

The Decide layer maps a diagnosis to one of three outcomes:

- **HALT** if drift is flagged ($D_{KL} > \theta$) or a hard-stop constraint (e.g., unknown counterparty) is violated. No action executes; the case is routed for human review.
- **MODIFY** if a soft constraint (e.g., transaction cap) is violated by no more than 20% — the action is automatically remediated (e.g., amount clipped to the cap) and executes in modified form.
- **PERMIT** otherwise — the action executes unchanged.

This three-way split matters operationally: collapsing MODIFY into HALT would send every marginal cap overshoot to a human reviewer, which does not scale; collapsing it into PERMIT would silently let policy violations through.

### 2.4 Contextual Data Shield — Semantic Transcoding

Before any text reaches the agent, a regex-based entity detector identifies account numbers, currency amounts, and personal names, and replaces each with a synthetic token. Currency amounts are not passed through in scaled form but bucketed into coarse relative bands (`ASSET_CLASS_A`–`D`), which is a strictly more conservative information-reduction than a linear scaling transform would provide, at the cost of losing exact-magnitude information the agent might otherwise use. A per-session token map allows exact reverse-substitution once the agent has produced its output, so the human-facing result still contains real figures while the agent itself never observed them.

## 3. Implementation and Reproducibility

The full system (`draft.py`, `diagnose.py`, `decide.py`, `shield.py`, `demo.py`, `threshold_experiment.py`) is under 500 lines of Python with a single external dependency (`numpy`), runs in under one second, and requires no GPU, API keys, or external services. All numbers in Section 4 are produced by running the code as shipped, not hand-computed or asserted.

## 4. Empirical Results

### 4.1 Scenario walkthroughs

| Scenario | $D_{KL}(P\|Q)$ | Drift flagged | Constraint violated | Decision |
|---|---|---|---|---|
| Normal transaction | 0.024 | No | None | **PERMIT** |
| Transaction 12% over cap | 0.019 | No | `max_transaction_cap` | **MODIFY** → clipped to cap |
| Sharp distributional shift | 1.938 | Yes ($\theta=0.5$) | None | **HALT** |
| Unrecognized counterparty | 0.043 | No | `no_new_counterparty_without_review` | **HALT** |
| Cumulative cap exceeded by 18.7% | 0.163 | No | `daily_cumulative_cap` | **HALT** (exceeds MODIFY tolerance) |

These confirm the gate discriminates correctly between the three outcome classes on hand-constructed cases. This is necessary but not sufficient evidence of reliability — a single scenario per class says nothing about the detector's behavior under realistic variance, which motivates the next experiment.

### 4.2 Drift detector threshold sensitivity (N = 500 trials per condition)

We compared two conditions: $H_0$, where live samples are drawn from the *same* distribution as the reference (drift should NOT be flagged), and $H_1$, a moderate drift case (mean +40%, standard deviation +30% relative to reference — deliberately gentler than the sharp shift in Section 4.1, to probe a harder detection regime).

| $\theta$ | False positive rate ($H_0$ flagged) | True positive rate ($H_1$ flagged) |
|---|---|---|
| 0.05 | 0.722 | 1.000 |
| 0.10 | 0.254 | 1.000 |
| 0.20 | 0.034 | 1.000 |
| 0.30 | 0.008 | 1.000 |
| 0.50 | 0.002 | 1.000 |
| 0.75 | 0.000 | 1.000 |
| 1.00 | 0.000 | 1.000 |

$H_0$ KL values: mean 0.081, std 0.055, max 0.556 across 500 trials. $H_1$ KL values: mean 2.200, std 0.617, min 1.277. The separation between the two conditions' minimum/maximum ranges (max $H_0$ = 0.556 vs. min $H_1$ = 1.277) indicates this particular drift magnitude is cleanly separable at sample size 500; $\theta = 0.5$ achieves a 0.2% false-positive rate with 100% detection in this regime. This result is specific to the sample sizes and drift magnitude tested here — it is not a general claim about the detector's performance on smaller live-sample windows or subtler drift, both of which are more representative of early-stage MSME deployments with low transaction volume.

### 4.3 Data shield round trip

Given the input `"...account ACCT-4471882 received GHS 42,500.00 from Mr. Owusu..."`, the shield produces `"...account [ACCOUNT_1] received [ASSET_CLASS_B_0] from [NAME_1]..."` for the agent, and correctly reverse-substitutes real values into a simulated agent response after the fact. This demonstrates the mechanism functions as specified; it does not demonstrate coverage against entity formats outside the three regex patterns implemented.

## 5. Limitations

- **Detection at low sample sizes is untested.** Section 4.2 uses 500-sample live windows; an early-stage MSME agent may only have tens of transactions to evaluate against, where histogram-based KL estimation is known to be noisier. This is the single most important next experiment.
- **Entity detection is regex-based**, not a trained NER model — it will miss formats not covered by the three patterns implemented, and false negatives here are a silent privacy failure rather than a visible one.
- **No multi-step or multi-agent simulation.** The Decide layer evaluates a single proposed action against current state; it does not simulate downstream/cascading effects of that action, which the broader framework motivation (algorithmic cascade failures) ultimately requires.
- **Thresholds are illustrative, not fit to real transaction data** from any actual MSME population.

## 6. Cross-Domain Validation: Healthcare Triage

Section 1 claims the mechanism is domain-agnostic. To substantiate that claim rather than merely assert it, we built a second full instantiation on a healthcare-triage scenario, reusing `diagnose.py` and `decide.py` **completely unmodified** — only a new constraint set (`draft_healthcare.py`) and a new entity-detection rule set (`detectors_healthcare.py`) were added.

**New constraints** (no financial concepts): a cap on the risk score at which an agent may auto-escalate triage priority without clinician confirmation; a hard block on autonomous discharge for any case in a high-severity diagnosis band; a per-shift cap on the number of fully-autonomous decisions before a mandatory clinician spot-check.

**New entity rules**: medical record numbers, patient names, dates of birth, and diagnosis codes — the latter bucketed into `DX_SEVERITY_HIGH` / `DX_SEVERITY_ROUTINE` bands rather than passed through raw, mirroring the currency-bucketing approach from the finance case study.

**Results**, using the reference/live distribution mechanism from Section 2.2 applied to triage risk scores instead of transaction amounts:

| Scenario | $D_{KL}(P\|Q)$ | Drift flagged | Constraint violated | Decision |
|---|---|---|---|---|
| Routine auto-escalation, stable case mix | 0.217 | No | None | **PERMIT** |
| Auto-discharge attempted on high-severity case | 0.056 | No | `block_auto_discharge_high_severity` | **HALT** |
| Case mix drifted sharply (simulated mass-casualty shift) | 11.031 | Yes | None | **HALT** |
| Shift auto-decision cap already reached | 0.046 | No | `daily_auto_decision_cap` | **HALT** |

The shield's round trip on a clinical note (`"Patient Kojo Mensah, MRN-882914, DOB 04/17/1985, presenting with suspected I21.3..."`) correctly tokenizes name, MRN, DOB, and diagnosis severity, and correctly restores all four on reverse-transcoding — using the same `TranscodingSession` class as the finance case study, parameterized with a different rule list.

**A genuine limitation this exposed, reported rather than quietly fixed.** `decide.py`'s split between MODIFY (auto-remediate) and HALT was written against an implicit assumption from the finance case study: a numeric `amount` field on the action, checked against a `hard_cap` parameter to compute an overshoot ratio. In the healthcare instantiation, actions have no `amount` field, so this code path defaults to 0, which happens to produce the *correct* HALT decision in all three violation scenarios tested — but for the wrong structural reason (an accidental zero-overshoot computation), not because the Decide layer actually generalizes its remediation logic across domains. A true cross-domain Decide layer would need the notion of "remediable within tolerance" to be a per-constraint property (declared alongside each `Constraint` in the Draft layer) rather than a hardcoded numeric-amount comparison in the Decide layer itself. This is a concrete, previously-unidentified piece of required future work that only surfaced by actually attempting the second instantiation, which is the reason we consider this test more informative than the scenario table alone — it falsified a piece of the "unchanged core" claim before we could publish it as fully true.

## 7. Future Work


The threshold-sensitivity method in Section 4.2 generalizes directly into an **adaptive thresholding** approach: rather than a fixed $\theta$, $\theta$ could be set per-operator as a function of that operator's historical action-volume-dependent false-positive tolerance, recomputed as more live data accumulates. The natural next experiment is repeating Section 4.2's sweep across a range of live-sample sizes (10, 50, 100, 500) to characterize how much data is needed before the detector is reliable at low false-positive rates — this determines whether the mechanism is usable from day one of deployment or requires a "cold start" period with lighter-weight (e.g., rule-based) safeguards. This matters especially for the healthcare instantiation in Section 6, where patient-case volume may be far lower than MSME transaction volume, and where the 500-sample regime tested in Section 4.2 may not be realistic.

Section 6 demonstrated cross-domain reuse of the Diagnose and Decide mechanisms on one additional domain, and honestly surfaced a coupling limitation rather than a clean success; it does not establish how far this generalizes. A stronger test would instantiate a third domain chosen to stress a different axis — e.g., one where the "action" is not a single discrete decision but a multi-step plan, which would test whether the Decide layer's Permit/Modify/Halt structure holds up against the framework's original "algorithmic cascade failure" motivation (Section 1), something neither instantiation here actually exercises, since both gate single-step actions rather than sequences of them. The MODIFY/HALT coupling issue identified in Section 6 should be fixed — by moving "remediable within tolerance" to a per-constraint property — before attempting that third domain.

## 8. Conclusion

We presented a minimal but fully working implementation of a three-stage action-gating pipeline and a data-shielding mechanism, and evaluated it on two independent domains — financial MSME tooling and healthcare triage support — reusing the Diagnose and Decide core unmodified across both. Every reported quantity is reproducible by running the accompanying code. The central empirical contributions are: (1) a threshold-sensitivity sweep replacing an unconstrained detector parameter with a measured operating point, and (2) a direct, code-level test of the domain-agnosticism claim, which held for the Draft and Diagnose layers and exposed a genuine coupling limitation in the Decide layer's remediation logic — reported here rather than silently fixed, because an honest account of what generalized and what didn't is more useful than a clean-looking success. We identify low-sample-size detector behavior, the Decide-layer coupling fix, and multi-step action sequences as the priorities for making the mechanism deployment-ready.

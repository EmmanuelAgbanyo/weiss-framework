# Weiss Framework — Minimal Working Prototype

A runnable implementation of the core safety mechanism described in the
Weiss Framework: a domain-agnostic "Draft → Diagnose → Decide" (3Ds) gating
pipeline for autonomous agent actions, plus a contextual data shield for
sensitive-entity protection. The Diagnose and Decide layers make no
domain-specific assumptions; only the constraint predicates and entity
patterns are specific to whichever domain instantiates them.

This prototype is instantiated on two independent domains — a financial
(MSME) case study and a healthcare-triage case study — because having two
working instantiations that share the same core code is direct evidence
for the domain-agnostic claim, rather than an assertion of it. It is a
prototype demonstrating the mechanism, not the full Aura production system.
See `paper.md` Section 6 for exactly what was and wasn't reused across the
two domains, including a genuine coupling limitation the exercise exposed.

## Run it

```bash
pip install numpy

# Financial-agent case study
python3 demo.py
python3 threshold_experiment.py

# Healthcare-triage case study (second domain, same core Diagnose/Decide code)
python3 demo_healthcare.py
```

No other dependencies. Each script runs in well under 1 second.

## Two domains, one core

`diagnose.py` and `decide.py` are reused **completely unmodified** by both
instantiations — `demo_healthcare.py` imports them directly from the
finance case study's files. Only two new files were written for the second
domain:

- `draft_healthcare.py` — new `Constraint` instances (auto-escalation risk
  cap, high-severity auto-discharge block, per-shift auto-decision cap),
  built on `Constraint`/`PolicySpace` from `draft.py` with zero changes to
  that file.
- `detectors_healthcare.py` — new `EntityRule` instances (MRN, patient
  name, DOB, diagnosis-severity band), built on the `EntityRule` class from
  `shield.py` with zero changes to that file.

**A real limitation this exposed:** `decide.py`'s MODIFY/HALT split
implicitly assumes a numeric `amount` field and a `hard_cap` parameter
(finance-specific). In the healthcare instantiation this produces the
*correct* decisions by accident (missing `amount` defaults to 0, forcing
HALT), not because the remediation logic actually generalizes. See
`paper.md` Section 6 for the full account — reported honestly rather than
quietly patched.

**Severity bands and risk scores in the healthcare case study are
synthetic placeholders for demonstrating the architecture — not real
clinical scoring or medical guidance.**

## What's actually implemented (not just described)

| File | Framework layer | What it computes |
|---|---|---|
| `draft.py` | Draft (Policy as Code) | Generic `Constraint`/`PolicySpace` classes — pure functions over `(state, action)`, matching the paper's `P = {c1, ..., cn}` formulation. Finance instances: max transaction cap, daily cumulative cap, unknown-counterparty block. |
| `draft_healthcare.py` | Draft (2nd domain) | Healthcare instances built on the same classes: auto-escalation risk cap, high-severity auto-discharge block, per-shift auto-decision cap. |
| `diagnose.py` | Diagnose (Runtime Evaluation) | Real `D_KL(P‖Q)` via histogram density estimation over reference vs. live samples (additive smoothing keeps it always well-defined), plus constraint violation checks. Used unmodified by both domains. |
| `decide.py` | Decide (Execution & Enforcement) | Deterministic gate: PERMIT / MODIFY / HALT. Used unmodified by both domains — see the coupling limitation noted above. |
| `shield.py` | Contextual Data Shield | Generic `EntityRule`/`TranscodingSession` classes: regex-based entity detection with reversible token mapping. `FINANCE_RULES` covers account numbers, currency amounts (bucketed into asset-class bands), and names. |
| `detectors_healthcare.py` | Contextual Data Shield (2nd domain) | `HEALTHCARE_RULES`: MRN, patient name, DOB, diagnosis code (bucketed into severity bands), built on the same `EntityRule` class. |
| `demo.py` | — | 5 finance gating scenarios + 1 shield round-trip, real inputs and real computed outputs. |
| `demo_healthcare.py` | — | 4 healthcare gating scenarios + 1 shield round-trip, real inputs and real computed outputs. |
| `threshold_experiment.py` | — | 500-trial-per-condition sweep of the drift detector's false-positive/true-positive rates across a range of θ (see `paper.md` Section 4.2). |
| `paper.md` | — | Full write-up: design, implementation, all empirical results, and honestly-reported limitations, including the cross-domain coupling bug. |

## Sample output (abridged, finance case study)

```
SCENARIO: Live distribution has drifted sharply from training data
  KL(P||Q) = 1.9379  (threshold θ = 0.5)
  drift_flagged = True
  >> DECISION: HALT
     rationale: KL divergence 1.938 exceeds safety threshold 0.500 —
     distributional drift detected. Routing to human-in-the-loop.

SCENARIO: Contextual Data Shield — Semantic Transcoding round-trip
  RAW: ...account ACCT-4471882 received GHS 42,500.00 from Mr. Owusu...
  TRANSCODED (what the agent sees): ...account [ACCOUNT_1] received
     [ASSET_CLASS_B_0] from [NAME_1]...
  REVERSE-TRANSCODED (final output): ...GHS 42,500.00 inflow from
     Mr. Owusu, held in ACCT-4471882...
```

## Sample output (abridged, healthcare case study)

```
SCENARIO: Case-mix distribution has drifted sharply (e.g. mass-casualty event)
  KL(P||Q) = 11.0313  (threshold θ = 0.5)
  drift_flagged = True
  >> DECISION: HALT

SCENARIO: Contextual Data Shield -- Healthcare entity round-trip
  RAW: Patient Kojo Mensah, MRN-882914, DOB 04/17/1985, presenting with
     suspected I21.3 -- recommend urgent cardiology review.
  TRANSCODED: [PATIENT_NAME_1], [MRN_1], DOB [DOB_1], presenting with
     suspected [DX_SEVERITY_HIGH_1] -- recommend urgent cardiology review.
  REVERSE-TRANSCODED: Patient Kojo Mensah (MRN-882914) flagged I21.3 --
     recommend immediate escalation.
```

## Known limitations (honest scope notes)

- KL divergence is estimated via fixed-width histograms — fine for a
  1-D demo, but a production system would need adaptive binning or a
  kernel density approach for higher-dimensional state.
- Detection at low sample sizes is untested (see `paper.md` Section 4.2/5)
  — the 500-sample regime tested here is easier than realistic low-volume
  early-stage deployments.
- The shield's entity detection is regex-based, which is fast and
  auditable but will miss entity formats outside the patterns defined
  here. A production version would pair this with a trained NER model,
  with the regex layer as a fast first-pass filter.
- The "simulate downstream effects" step described in the original
  framework document (full forward-simulation of an action's consequences)
  is not implemented here — this prototype checks constraints directly
  against the proposed action and current state, which covers the
  single-step case but not multi-step cascading effects.
- Thresholds (`θ = 0.5`, finance caps, `20%` modify tolerance) are
  illustrative constants, not fit to real transaction or clinical data.
- The Decide layer's MODIFY/HALT split is coupled to a finance-specific
  `amount`/`hard_cap` assumption that does not actually generalize across
  domains yet, despite producing correct output in the healthcare case
  study tested here (see `paper.md` Section 6 for the full account).

These are exactly the open problems the framework's "Future Research"
section (adaptive thresholding, multi-agent alignment, homomorphic
validation) is meant to address.

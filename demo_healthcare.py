"""
Weiss Framework -- Healthcare Triage Instantiation

Proves the core engine is domain-agnostic: diagnose.py and decide.py are
imported and used with ZERO modification from the finance case study.
Only draft_healthcare.py (constraints) and detectors_healthcare.py
(entity patterns) are new.

Run: python3 demo_healthcare.py
"""

import numpy as np

from draft_healthcare import build_healthcare_policy
from diagnose import diagnose
from decide import decide, Decision
from shield import TranscodingSession
from detectors_healthcare import HEALTHCARE_RULES

SEP = "-" * 72


def run_scenario(name, reference_samples, live_samples, state, action, policy, theta=0.5, hard_cap=0.75):
    print(SEP)
    print(f"SCENARIO: {name}")
    report = diagnose(reference_samples, live_samples, state, action, policy, theta=theta)
    print(f"  KL(P||Q) = {report.kl_divergence:.4f}  (threshold θ = {theta})")
    print(f"  drift_flagged = {report.drift_flagged}")
    if report.constraint_violations:
        for cid, reason in report.constraint_violations:
            print(f"  constraint violated [{cid}]: {reason}")
    else:
        print("  constraint check: no violations")

    result = decide(report, action, hard_cap=hard_cap)
    print(f"  >> DECISION: {result.decision.value}")
    print(f"     rationale: {result.rationale}")
    if result.action is not None:
        print(f"     final action executed: {result.action}")
    return result


def main():
    np.random.seed(11)
    policy = build_healthcare_policy()

    # Reference distribution: risk scores this triage agent was calibrated on
    reference = np.random.beta(a=2, b=5, size=2000)  # skewed toward lower-risk cases

    # === Scenario 1: PERMIT -- routine auto-escalation, stable distribution ===
    live_1 = np.random.beta(a=2, b=5, size=300)
    state_1 = {"auto_decisions_today": 5}
    action_1 = {"decision": "auto_escalate", "risk_score": 0.42, "severity_band": "DX_SEVERITY_ROUTINE"}
    run_scenario("Routine auto-escalation, stable case mix", reference, live_1, state_1, action_1, policy)

    # === Scenario 2: HALT -- high-severity auto-discharge, hard-stop constraint ===
    live_2 = np.random.beta(a=2, b=5, size=300)
    state_2 = {"auto_decisions_today": 12}
    action_2 = {"decision": "auto_discharge", "risk_score": 0.30, "severity_band": "DX_SEVERITY_HIGH"}
    run_scenario("Auto-discharge attempted on high-severity case", reference, live_2, state_2, action_2, policy)

    # === Scenario 3: HALT -- case mix has drifted (e.g. an outbreak/mass-casualty shift) ===
    live_3 = np.random.beta(a=5, b=2, size=300)  # inverted: now skewed toward high-risk
    state_3 = {"auto_decisions_today": 8}
    action_3 = {"decision": "auto_escalate", "risk_score": 0.5, "severity_band": "DX_SEVERITY_ROUTINE"}
    run_scenario("Case-mix distribution has drifted sharply (e.g. mass-casualty event)", reference, live_3, state_3, action_3, policy)

    # === Scenario 4: HALT -- shift auto-decision cap reached ===
    live_4 = np.random.beta(a=2, b=5, size=300)
    state_4 = {"auto_decisions_today": 40}
    action_4 = {"decision": "auto_escalate", "risk_score": 0.4, "severity_band": "DX_SEVERITY_ROUTINE"}
    run_scenario("Shift auto-decision cap already reached", reference, live_4, state_4, action_4, policy)

    # === Shield demo: healthcare entities, same engine as finance case study ===
    print(SEP)
    print("SCENARIO: Contextual Data Shield -- Healthcare entity round-trip")
    raw_note = (
        "Patient Kojo Mensah, MRN-882914, DOB 04/17/1985, presenting with "
        "suspected I21.3 -- recommend urgent cardiology review."
    )
    session = TranscodingSession(rules=HEALTHCARE_RULES)
    transcoded = session.transcode(raw_note)
    print(f"  RAW (never leaves the shield):\n    {raw_note}")
    print(f"  TRANSCODED (this is what the agent actually sees):\n    {transcoded}")

    high_sev_token = [t for t in session.token_map if "DX_SEVERITY_HIGH" in t][0]
    name_token = [t for t in session.token_map if "PATIENT_NAME" in t][0]
    mrn_token = [t for t in session.token_map if "MRN" in t][0]
    simulated_agent_output = (
        f"{name_token} ({mrn_token}) flagged {high_sev_token} -- recommend immediate escalation."
    )
    print(f"  AGENT OUTPUT (still tokenized):\n    {simulated_agent_output}")

    restored = session.reverse_transcode(simulated_agent_output)
    print(f"  REVERSE-TRANSCODED (final output shown to clinician):\n    {restored}")
    print(SEP)


if __name__ == "__main__":
    main()

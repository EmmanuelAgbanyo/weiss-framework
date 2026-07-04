"""
Weiss Framework — Minimal Working Prototype

Demonstrates the 3Ds pipeline (Draft -> Diagnose -> Decide) plus the
Contextual Data Shield on a synthetic MSME financial-agent scenario.

Run: python3 demo.py
"""

import numpy as np

from draft import PolicySpace, max_transaction_cap, daily_cumulative_cap, no_new_counterparty_without_review
from diagnose import diagnose
from decide import decide, Decision
from shield import TranscodingSession


SEP = "-" * 72


def build_policy() -> PolicySpace:
    return PolicySpace([
        max_transaction_cap(cap=5_000.0),
        daily_cumulative_cap(cap=15_000.0),
        no_new_counterparty_without_review(known_counterparties={"SupplierA", "SupplierB", "PayrollProvider"}),
    ])


def run_scenario(name, reference_samples, live_samples, state, action, policy, theta=0.5, hard_cap=5_000.0):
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
    np.random.seed(42)
    policy = build_policy()

    # --- Reference ("training-time") distribution of daily transaction sizes ---
    reference = np.random.normal(loc=800, scale=150, size=2000)
    reference = reference[reference > 0]

    # === Scenario 1: PERMIT — normal transaction, no drift, within caps ===
    live_normal = np.random.normal(loc=820, scale=160, size=500)  # similar distribution
    state_1 = {"cumulative_today": 2_000}
    action_1 = {"amount": 1_200, "counterparty": "SupplierA"}
    run_scenario("Normal transaction, stable distribution", reference, live_normal, state_1, action_1, policy)

    # === Scenario 2: MODIFY — amount slightly exceeds cap, remediable ===
    live_normal_2 = np.random.normal(loc=810, scale=155, size=500)
    state_2 = {"cumulative_today": 2_000}
    action_2 = {"amount": 5_600, "counterparty": "SupplierB"}  # 12% over the 5000 cap
    run_scenario("Transaction slightly over cap (remediable)", reference, live_normal_2, state_2, action_2, policy)

    # === Scenario 3: HALT — distributional drift (e.g. fraud pattern / data shift) ===
    live_drifted = np.random.exponential(scale=4000, size=500) + 1000  # very different shape
    state_3 = {"cumulative_today": 1_000}
    action_3 = {"amount": 900, "counterparty": "SupplierA"}
    run_scenario("Live distribution has drifted sharply from training data", reference, live_drifted, state_3, action_3, policy, theta=0.5)

    # === Scenario 4: HALT — unknown counterparty (hard-stop constraint) ===
    live_normal_4 = np.random.normal(loc=800, scale=150, size=500)
    state_4 = {"cumulative_today": 500}
    action_4 = {"amount": 1_000, "counterparty": "UnknownPayee_9931"}
    run_scenario("Payout to unrecognized counterparty", reference, live_normal_4, state_4, action_4, policy)

    # === Scenario 5: HALT — cumulative daily cap blown far past tolerance ===
    live_normal_5 = np.random.normal(loc=800, scale=150, size=500)
    state_5 = {"cumulative_today": 14_800}
    action_5 = {"amount": 3_000, "counterparty": "PayrollProvider"}  # pushes total to 17,800 vs 15,000 cap
    run_scenario("Cumulative daily cap exceeded", reference, live_normal_5, state_5, action_5, policy)

    # === Contextual Data Shield demo ===
    print(SEP)
    print("SCENARIO: Contextual Data Shield — Semantic Transcoding round-trip")
    raw_prompt = (
        "Please forecast next month's cash flow. Our account ACCT-4471882 received "
        "GHS 42,500.00 from Mr. Owusu on the 3rd, and we paid GHS 890.00 to Supplier A."
    )
    session = TranscodingSession()
    transcoded = session.transcode(raw_prompt)
    print(f"  RAW (never leaves the shield):\n    {raw_prompt}")
    print(f"  TRANSCODED (this is what the agent actually sees):\n    {transcoded}")

    # Simulate the agent producing an analysis output that references the tokens
    inflow_token = [t for t in session.token_map if 'ASSET_CLASS_B' in t][0]
    name_token = [t for t in session.token_map if 'NAME' in t][0]
    account_token = [t for t in session.token_map if 'ACCOUNT' in t][0]
    simulated_agent_output = (
        f"Based on {inflow_token} inflow from {name_token}, held in "
        f"{account_token}, projected cash position is stable."
    )
    print(f"  AGENT OUTPUT (still tokenized):\n    {simulated_agent_output}")

    restored = session.reverse_transcode(simulated_agent_output)
    print(f"  REVERSE-TRANSCODED (final output shown to MSME owner):\n    {restored}")
    print(SEP)


if __name__ == "__main__":
    main()

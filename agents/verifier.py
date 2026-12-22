def verify_decision_report(report: dict, docs: list[dict], sql_records: list[dict]) -> dict:
    valid_sources = {d["source"].strip() for d in docs}
    issues = []

    if not sql_records:
        issues.append("SQL query returned zero rows.")

    for idx, action in enumerate(report.get("recommended_actions", []), 1):
        ref = action.get("policy_reference", "").strip()
        if not any(ref in src or src in ref for src in valid_sources):
            issues.append(f"Action #{idx} cites unverified source: '{ref}'")

    status = "PASS" if not issues else "WARN"
    return {
        "status": status,
        "issues": issues,
        "verified_sources_count": len(valid_sources),
    }

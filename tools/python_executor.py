import pandas as pd

def compute_deterministic_metrics(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"row_count": 0, "summary": {}, "simulations": []}

    summary = {"row_count": int(len(df))}
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    for col in numeric_cols:
        summary[f"{col}_total"] = round(float(df[col].sum()), 2)
        summary[f"{col}_mean"] = round(float(df[col].mean()), 2)

    simulations = []
    required_cols = {"gross_revenue", "discount_rate", "cogs", "freight_cost", "gross_profit"}
    if required_cols.issubset(set(df.columns)):
        # Scenario A: Cap discount at 12% per SOP-FIN-04
        capped_disc = df["discount_rate"].clip(upper=0.12)
        sim_net_rev_a = df["gross_revenue"] * (1 - capped_disc)
        sim_gp_a = sim_net_rev_a - df["cogs"] - df["freight_cost"]
        delta_gp_a = round(float(sim_gp_a.sum() - df["gross_profit"].sum()), 2)
        if delta_gp_a > 0:
            simulations.append({
                "scenario": "Cap promotional discounts at 12% (SOP-FIN-04)",
                "projected_gross_profit_gain": delta_gp_a,
                "new_avg_margin_pct": round(float((sim_gp_a.sum() / sim_net_rev_a.sum()) * 100), 2),
            })

        # Scenario B: Shift to ground LTL carriers (-45% freight per STRAT-PLAYBOOK-09)
        sim_freight_b = df["freight_cost"] * 0.55
        net_rev_curr = df["gross_revenue"] * (1 - df["discount_rate"])
        sim_gp_b = net_rev_curr - df["cogs"] - sim_freight_b
        delta_gp_b = round(float(sim_gp_b.sum() - df["gross_profit"].sum()), 2)
        if delta_gp_b > 0:
            simulations.append({
                "scenario": "Shift non-urgent freight to ground LTL carriers (-45% freight cost)",
                "projected_gross_profit_gain": delta_gp_b,
                "new_avg_margin_pct": round(float((sim_gp_b.sum() / net_rev_curr.sum()) * 100), 2),
            })

        # Scenario C: Combined intervention
        sim_gp_c = sim_net_rev_a - df["cogs"] - sim_freight_b
        delta_gp_c = round(float(sim_gp_c.sum() - df["gross_profit"].sum()), 2)
        if delta_gp_c > 0:
            simulations.append({
                "scenario": "Combined: 12% Discount Cap + Ground LTL Freight Shift",
                "projected_gross_profit_gain": delta_gp_c,
                "new_avg_margin_pct": round(float((sim_gp_c.sum() / sim_net_rev_a.sum()) * 100), 2),
            })

    return {"summary": summary, "simulations": simulations}

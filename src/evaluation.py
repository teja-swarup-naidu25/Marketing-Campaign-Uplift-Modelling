"""Uplift curves, Qini/AUUC summaries, uncertainty intervals and subgroup effects."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.stats import norm


def ate_with_ci(data: pd.DataFrame, treatment: str, outcome: str,
                control="No E-Mail") -> dict:
    t = data.loc[data.segment == treatment, outcome].astype(float).to_numpy()
    c = data.loc[data.segment == control, outcome].astype(float).to_numpy()
    if len(t) < 2 or len(c) < 2:
        return {"treatment": treatment, "control": control, "outcome": outcome,
                "effect": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan}
    effect = float(t.mean() - c.mean())
    se = float(np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c)))
    z = effect / se if se > 0 else 0.0
    p = float(2 * norm.sf(abs(z)))
    return {
        "treatment": treatment, "control": control, "outcome": outcome,
        "n_treatment": int(len(t)), "n_control": int(len(c)),
        "treatment_mean": float(t.mean()), "control_mean": float(c.mean()),
        "effect": effect, "standard_error": se,
        "ci_low": effect - 1.96 * se, "ci_high": effect + 1.96 * se,
        "p_value": p,
    }


def uplift_curve(y, treatment_indicator, uplift_score, treatment_rate=None):
    """Return a Qini-style cumulative incremental response curve.

    At each ranked prefix, incremental positives =
    treated positives - control positives * cumulative treated/control ratio.
    """
    y = np.asarray(y, dtype=float)
    w = np.asarray(treatment_indicator, dtype=int)
    score = np.asarray(uplift_score, dtype=float)
    order = np.argsort(-score, kind="mergesort")
    y, w = y[order], w[order]
    cum_t = np.cumsum(w)
    cum_c = np.cumsum(1 - w)
    cum_yt = np.cumsum(y * w)
    cum_yc = np.cumsum(y * (1 - w))
    gain = np.zeros(len(y), dtype=float)
    valid = cum_c > 0
    gain[valid] = cum_yt[valid] - cum_yc[valid] * cum_t[valid] / cum_c[valid]
    # The zero-origin is included for area calculations.
    x = np.arange(1, len(y) + 1, dtype=float) / len(y)
    return x, gain, order


def uplift_metrics(y, treatment_indicator, uplift_score, k_values=(0.1, 0.2, 0.3, 0.5)):
    y = np.asarray(y, dtype=float)
    w = np.asarray(treatment_indicator, dtype=int)
    scores = np.asarray(uplift_score, dtype=float)
    x, gain, order = uplift_curve(y, w, scores)
    auuc = float(trapezoid(np.r_[0.0, gain], np.r_[0.0, x]))
    qini = float(auuc - 0.5 * gain[-1])  # Area above the random-ranking diagonal.
    sorted_y, sorted_w = y[order], w[order]
    n = len(y)
    result = {"auuc": auuc, "qini_coefficient": qini, "uplift_at_100": float(gain[-1] / max(1, n))}
    for k in k_values:
        m = max(1, int(round(n * k)))
        yt = sorted_y[:m][sorted_w[:m] == 1]
        yc = sorted_y[:m][sorted_w[:m] == 0]
        uplift = float(yt.mean() - yc.mean()) if len(yt) and len(yc) else np.nan
        result[f"uplift_at_{int(k*100)}pct"] = uplift
    return result, (x, gain)


def evaluate_subgroups(data: pd.DataFrame, treatment: str, outcome: str,
                       subgroup_cols=("channel", "zip_code", "newbie", "history_segment"),
                       control="No E-Mail", min_group=150):
    records = []
    for col in subgroup_cols:
        for value, subset in data.groupby(col, dropna=False):
            n_t = int((subset.segment == treatment).sum())
            n_c = int((subset.segment == control).sum())
            if n_t < min_group or n_c < min_group:
                continue
            effect = ate_with_ci(subset, treatment, outcome, control)
            records.append({"feature": col, "level": str(value), **effect})
    return pd.DataFrame(records)


def budget_scenario(data, predicted_spend_uplift, contact_cost=0.05,
                    fractions=(0.05, 0.1, 0.2, 0.3, 0.5)):
    """Estimate targeting scenarios from predicted incremental spend.

    Observed incremental spend in the ranked test prefix is estimated from randomized
    treatment/control assignments. Contact cost is an explicit scenario assumption.
    """
    work = data.copy()
    work["predicted_incremental_spend"] = np.asarray(predicted_spend_uplift)
    work = work.sort_values("predicted_incremental_spend", ascending=False).reset_index(drop=True)
    rows = []
    for frac in fractions:
        m = max(1, int(round(len(work) * frac)))
        top = work.iloc[:m]
        t = top.loc[top.segment != "No E-Mail", "spend"].astype(float)
        c = top.loc[top.segment == "No E-Mail", "spend"].astype(float)
        # In this pair-specific subset, caller supplies only treatment and control.
        treated_label = top.loc[top.segment != "No E-Mail", "segment"].mode()
        treatment_name = treated_label.iloc[0] if len(treated_label) else "Treatment"
        incremental_per_customer = float(t.mean() - c.mean()) if len(t) and len(c) else np.nan
        estimated_incremental = incremental_per_customer * m
        cost = float(contact_cost * m)
        rows.append({
            "target_fraction": frac, "customers_targeted": m,
            "treatment_customers_in_top_group": int(len(t)),
            "control_customers_in_top_group": int(len(c)),
            "estimated_incremental_spend_per_customer": incremental_per_customer,
            "estimated_incremental_spend_total": estimated_incremental,
            "assumed_contact_cost_per_customer": contact_cost,
            "assumed_campaign_cost": cost,
            "incremental_spend_less_contact_cost": estimated_incremental - cost if np.isfinite(estimated_incremental) else np.nan,
            "treatment_group_mode": treatment_name,
        })
    return pd.DataFrame(rows)

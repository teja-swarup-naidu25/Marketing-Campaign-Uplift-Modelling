"""Create EDA, randomized-effect, uplift-curve and model-comparison visuals."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import PROCESSED_DIR, REPORT_DIR, FIGURE_DIR, TREATMENTS, CONTROL


def _save(fig, filename):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def create_eda_plots():
    df = pd.read_csv(PROCESSED_DIR / "hillstrom_clean.csv")
    arm = df.groupby("segment").agg(
        customers=("segment","size"), visit_rate=("visit","mean"),
        conversion_rate=("conversion","mean"), mean_spend=("spend","mean")
    ).reindex([CONTROL] + TREATMENTS)
    fig, ax = plt.subplots(figsize=(9,5))
    ax.bar(arm.index, arm.visit_rate)
    ax.set_title("Website visit rate by randomized email arm")
    ax.set_ylabel("Visit rate"); ax.tick_params(axis="x", rotation=15)
    _save(fig,"01_visit_rate_by_arm.png")

    fig, ax = plt.subplots(figsize=(9,5))
    ax.bar(arm.index, arm.conversion_rate)
    ax.set_title("Purchase conversion rate by randomized email arm")
    ax.set_ylabel("Conversion rate"); ax.tick_params(axis="x", rotation=15)
    _save(fig,"02_conversion_rate_by_arm.png")

    fig, ax = plt.subplots(figsize=(9,5))
    ax.bar(arm.index, arm.mean_spend)
    ax.set_title("Average customer spend by randomized email arm")
    ax.set_ylabel("Mean spend per assigned customer"); ax.tick_params(axis="x", rotation=15)
    _save(fig,"03_mean_spend_by_arm.png")

    fig, ax = plt.subplots(figsize=(9,5))
    ax.hist(df.history, bins=40)
    ax.set_title("Historical customer spending distribution")
    ax.set_xlabel("Historical spend"); ax.set_ylabel("Customers")
    _save(fig,"04_history_distribution.png")

    fig, ax = plt.subplots(figsize=(9,5))
    df.recency.value_counts().sort_index().plot(kind="bar", ax=ax)
    ax.set_title("Customer recency distribution"); ax.set_xlabel("Months since last purchase")
    ax.set_ylabel("Customers")
    _save(fig,"05_recency_distribution.png")

    channel = df.groupby(["channel","segment"]).visit.mean().unstack()
    channel.plot(kind="bar", figsize=(10,5), ax=plt.subplots(figsize=(10,5))[1])
    fig = plt.gcf()
    plt.title("Visit rate by acquisition channel and email assignment")
    plt.ylabel("Visit rate"); plt.xlabel("Channel")
    _save(fig,"06_visit_by_channel_and_arm.png")

    hist = df.groupby(["history_segment","segment"]).visit.mean().unstack()
    ax = hist.plot(kind="bar", figsize=(11,5))
    fig = ax.get_figure()
    ax.set_title("Visit rate by prior-spend segment and email assignment")
    ax.set_ylabel("Visit rate"); ax.set_xlabel("Historical spend segment")
    ax.tick_params(axis="x", rotation=20)
    _save(fig,"07_visit_by_history_segment.png")

    newbie = df.groupby(["newbie","segment"]).visit.mean().unstack()
    ax = newbie.plot(kind="bar", figsize=(9,5))
    fig = ax.get_figure()
    ax.set_title("Visit rate by new-customer flag and email assignment")
    ax.set_ylabel("Visit rate"); ax.set_xlabel("New customer (0/1)")
    _save(fig,"08_visit_by_newbie.png")

    balance_path = REPORT_DIR / "randomization_balance.csv"
    if balance_path.exists():
        balance = pd.read_csv(balance_path)
        max_balance = balance.groupby(["treatment", "feature"])["absolute_smd"].max().reset_index()
        pivot = max_balance.pivot(index="feature", columns="treatment", values="absolute_smd")
        ax = pivot.plot(kind="barh", figsize=(10,6))
        fig = ax.get_figure()
        ax.axvline(0.1, color="red", linestyle="--", linewidth=1, label="0.10 heuristic")
        ax.set_title("Pre-treatment covariate balance (maximum absolute SMD)")
        ax.set_xlabel("Maximum absolute standardized mean difference")
        ax.legend()
        _save(fig,"09_randomization_balance.png")

    arm.reset_index().to_csv(REPORT_DIR / "arm_descriptive_statistics.csv", index=False)
    return arm.reset_index()


def create_all_plots():
    create_eda_plots()
    val = pd.read_csv(REPORT_DIR / "validation_model_comparison.csv")
    test = pd.read_csv(REPORT_DIR / "test_model_comparison.csv")
    for outcome in ["visit","conversion"]:
        for treatment in TREATMENTS:
            sub = test[(test.outcome == outcome) & (test.treatment == treatment)].sort_values("qini_coefficient")
            fig, ax = plt.subplots(figsize=(9,5))
            ax.barh(sub.model, sub.qini_coefficient)
            ax.set_title(f"Held-out Qini coefficient — {outcome}, {treatment} vs control")
            ax.set_xlabel("Qini coefficient (area above random-ranking diagonal)")
            _save(fig, f"qini_comparison_{outcome}_{'mens' if treatment == TREATMENTS[0] else 'womens'}.png")

    # Plot Qini curves for the best validation model of each campaign and outcome.
    from src.evaluation import uplift_metrics
    test = test.sort_values(["outcome","treatment","qini_coefficient"], ascending=[True,True,False])
    scored_dir = REPORT_DIR
    for outcome in ["visit","conversion"]:
        for treatment in TREATMENTS:
            key = "mens" if treatment == TREATMENTS[0] else "womens"
            score_file = scored_dir / f"test_scored_{outcome}_{key}.csv"
            if not score_file.exists():
                continue
            scored = pd.read_csv(score_file)
            subset = scored[scored.segment.isin([CONTROL,treatment])]
            w = (subset.segment == treatment).astype(int).to_numpy()
            y = subset[outcome].to_numpy()
            _, curve = uplift_metrics(y, w, subset.predicted_uplift.to_numpy())
            x, gain = curve
            fig, ax = plt.subplots(figsize=(8,5))
            ax.plot(np.r_[0,x], np.r_[0,gain], label="Selected model")
            ax.plot([0,1],[0,gain[-1]], linestyle="--", label="Random ranking")
            ax.set_title(f"Uplift/Qini curve — {outcome}, {treatment}")
            ax.set_xlabel("Fraction of customers targeted")
            ax.set_ylabel("Cumulative incremental outcomes")
            ax.legend()
            _save(fig, f"uplift_curve_{outcome}_{key}.png")

    for metric, title in [("auuc","AUUC"),("qini_coefficient","Qini coefficient"),
                          ("uplift_at_20pct","Uplift at top 20%")]:
        sub = val[val.outcome == "visit"].copy()
        fig, ax = plt.subplots(figsize=(11,6))
        labels = sub.treatment.str.replace(" E-Mail","",regex=False) + " | " + sub.model
        ax.barh(labels, sub[metric])
        ax.set_title(f"Validation model comparison — {title}")
        ax.set_xlabel(title)
        _save(fig,f"validation_{metric}.png")

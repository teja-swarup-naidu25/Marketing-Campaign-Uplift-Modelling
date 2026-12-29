"""Load, validate, clean and split the randomized Hillstrom email experiment."""
from __future__ import annotations
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from src.config import (
    DATA_FILE, PROCESSED_DIR, REPORT_DIR, RANDOM_STATE, TEST_SIZE,
    VALIDATION_SIZE, TREATMENTS, CONTROL, FEATURES, OUTCOMES,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES
)

EXPECTED_COLUMNS = FEATURES + ["segment"] + OUTCOMES


def load_and_clean(path=DATA_FILE) -> tuple[pd.DataFrame, dict]:
    path = str(path)
    if not __import__("pathlib").Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Put the Hillstrom CSV in raw_data/hillstrom.csv."
        )
    df = pd.read_csv(path)
    missing = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")

    original_rows = len(df)
    # There is no customer identifier in this release. Exact duplicate rows can
    # represent distinct customers with identical recorded values, so retain them.
    duplicate_rows = int(df.duplicated().sum())

    # Strictly pre-treatment customer attributes only.
    for col in NUMERIC_FEATURES:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in OUTCOMES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    allowed_segments = [CONTROL] + TREATMENTS
    df["segment"] = df["segment"].astype("string").str.strip().astype(object)
    unexpected = sorted(set(df["segment"].dropna().unique()) - set(allowed_segments))
    if unexpected:
        raise ValueError(f"Unexpected experiment arms: {unexpected}")

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("string").str.strip().fillna("Unknown").astype(object)

    # Ensure binary outcomes are correctly coded.
    for col in ["visit", "conversion"]:
        vals = set(df[col].dropna().unique())
        if not vals.issubset({0, 1}):
            raise ValueError(f"{col} must be binary 0/1; observed {sorted(vals)}.")
        df[col] = df[col].astype("int8")

    df["spend"] = df["spend"].fillna(0.0).clip(lower=0)
    df["recency"] = df["recency"].fillna(df["recency"].median())
    df["history"] = df["history"].fillna(df["history"].median())
    for col in ["mens", "womens", "newbie"]:
        df[col] = df[col].fillna(df[col].median()).astype("int8")

    # A conversion should be associated with a non-zero recorded spend in this dataset.
    conversion_spend_conflicts = int(((df["conversion"] == 1) & (df["spend"] <= 0)).sum())
    negative_spend_rows = int((pd.to_numeric(pd.read_csv(path, usecols=["spend"])["spend"], errors="coerce") < 0).sum())

    if df[["segment"] + FEATURES + OUTCOMES].isna().any().any():
        raise ValueError("Missing values remain after cleaning; inspect source data.")
    df = df.reset_index(drop=True)

    arm_summary = df.groupby("segment").agg(
        customers=("segment", "size"),
        visit_rate=("visit", "mean"),
        conversion_rate=("conversion", "mean"),
        mean_spend=("spend", "mean"),
        total_spend=("spend", "sum"),
        visitors=("visit", "sum"),
        conversions=("conversion", "sum")
    ).reset_index()

    # Randomization balance checks using pre-treatment covariates only.
    balance_records = []
    for treatment_name in TREATMENTS:
        treatment_rows = df[df.segment == treatment_name]
        control_rows = df[df.segment == CONTROL]
        for col in NUMERIC_FEATURES:
            x_t = treatment_rows[col].astype(float).to_numpy()
            x_c = control_rows[col].astype(float).to_numpy()
            pooled = np.sqrt((np.var(x_t, ddof=1) + np.var(x_c, ddof=1)) / 2)
            smd = (float(np.mean(x_t)) - float(np.mean(x_c))) / pooled if pooled > 0 else 0.0
            balance_records.append({
                "treatment": treatment_name, "feature": col, "level": "mean",
                "treatment_value": float(np.mean(x_t)), "control_value": float(np.mean(x_c)),
                "standardized_mean_difference": float(smd),
                "absolute_smd": float(abs(smd))
            })
        for col in CATEGORICAL_FEATURES:
            levels = sorted(set(df[col].astype(str).unique()))
            for level in levels:
                p_t = float((treatment_rows[col].astype(str) == level).mean())
                p_c = float((control_rows[col].astype(str) == level).mean())
                denom = np.sqrt((p_t * (1 - p_t) + p_c * (1 - p_c)) / 2)
                smd = (p_t - p_c) / denom if denom > 0 else 0.0
                balance_records.append({
                    "treatment": treatment_name, "feature": col, "level": level,
                    "treatment_value": p_t, "control_value": p_c,
                    "standardized_mean_difference": float(smd),
                    "absolute_smd": float(abs(smd))
                })
    balance = pd.DataFrame(balance_records)

    report = {
        "rows_original": int(original_rows),
        "rows_after_cleaning": int(len(df)),
        "exact_duplicate_rows_observed_and_retained": duplicate_rows,
        "missing_values_after_cleaning": int(df[EXPECTED_COLUMNS].isna().sum().sum()),
        "treatment_groups": {str(k): int(v) for k, v in df["segment"].value_counts().items()},
        "outcome_rates": {
            str(group): {
                "visit_rate": float(g["visit"].mean()),
                "conversion_rate": float(g["conversion"].mean()),
                "mean_spend": float(g["spend"].mean()),
            }
            for group, g in df.groupby("segment")
        },
        "conversion_without_positive_spend_rows": conversion_spend_conflicts,
        "randomization_balance_max_absolute_smd_by_campaign": {
            str(t): float(balance.loc[balance.treatment == t, "absolute_smd"].max())
            for t in TREATMENTS
        },
        "negative_spend_source_rows": negative_spend_rows,
        "features_used": FEATURES,
        "post_treatment_columns_excluded_from_features": ["segment", "visit", "conversion", "spend"],
        "note": "The dataset is a randomized three-arm email experiment. Estimate each email campaign against the no-email control separately."
    }
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "hillstrom_clean.csv", index=False)
    arm_summary.to_csv(REPORT_DIR / "experiment_arm_summary.csv", index=False)
    balance.to_csv(REPORT_DIR / "randomization_balance.csv", index=False)
    (REPORT_DIR / "data_quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return df, report


def split_experiment(df: pd.DataFrame):
    """Stratified random train/validation/test split preserving randomized arm proportions."""
    train_val, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["segment"]
    )
    train, validation = train_test_split(
        train_val, test_size=VALIDATION_SIZE / (1 - TEST_SIZE),
        random_state=RANDOM_STATE, stratify=train_val["segment"]
    )
    # Keep deterministic row ordering for reproducibility.
    train = train.sort_index().reset_index(drop=True)
    validation = validation.sort_index().reset_index(drop=True)
    test = test.sort_index().reset_index(drop=True)
    sizes = {
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "train_arms": {str(k): int(v) for k, v in train.segment.value_counts().items()},
        "validation_arms": {str(k): int(v) for k, v in validation.segment.value_counts().items()},
        "test_arms": {str(k): int(v) for k, v in test.segment.value_counts().items()},
        "split_method": "Random stratified split by randomized experimental arm (no timestamp field is available)."
    }
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    validation.to_csv(PROCESSED_DIR / "validation.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)
    (REPORT_DIR / "split_summary.json").write_text(json.dumps(sizes, indent=2), encoding="utf-8")
    return train, validation, test, sizes

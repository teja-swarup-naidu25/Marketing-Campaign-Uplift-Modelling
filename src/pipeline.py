"""Train and evaluate S-, T-, and X-Learners for both randomized email campaigns."""
from __future__ import annotations
import json
import joblib
import numpy as np
import pandas as pd
from src.config import (
    ROOT, PROCESSED_DIR, MODEL_DIR, REPORT_DIR, FIGURE_DIR,
    FEATURES, OUTCOMES, TREATMENTS, CONTROL, PRIMARY_OUTCOME
)
from src.data import load_and_clean, split_experiment
from src.estimators import make_model, MODEL_NAMES, _regressor_pipeline
from src.evaluation import ate_with_ci, uplift_metrics, evaluate_subgroups, budget_scenario
from src.plots import create_all_plots


def _fit_predict(name, treatment_name, frame_train, frame_eval, outcome):
    subset_train = frame_train[frame_train.segment.isin([CONTROL, treatment_name])].copy()
    subset_eval = frame_eval[frame_eval.segment.isin([CONTROL, treatment_name])].copy()
    model = make_model(name, treatment_name)
    model.fit(subset_train[FEATURES], subset_train.segment.to_numpy(), subset_train[outcome].to_numpy())
    uplift = model.predict_uplift(subset_eval[FEATURES])
    return model, subset_eval, uplift


def _spend_uplift_model(trainval, test, treatment_name):
    """T-learner regression for expected incremental spend per customer."""
    train_pair = trainval[trainval.segment.isin([CONTROL, treatment_name])]
    mt = train_pair.segment == treatment_name
    mc = train_pair.segment == CONTROL
    model_t, model_c = _regressor_pipeline(), _regressor_pipeline()
    model_t.fit(train_pair.loc[mt, FEATURES], train_pair.loc[mt, "spend"])
    model_c.fit(train_pair.loc[mc, FEATURES], train_pair.loc[mc, "spend"])
    uplift = model_t.predict(test[FEATURES]) - model_c.predict(test[FEATURES])
    return {"model_t": model_t, "model_c": model_c}, uplift


def run_pipeline(force=False):
    for d in [PROCESSED_DIR, MODEL_DIR, REPORT_DIR, FIGURE_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    print("[1/6] Load and validate experiment", flush=True)
    df, quality = load_and_clean()
    train, validation, test, split_info = split_experiment(df)
    (REPORT_DIR / "split_summary.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")

    print("[2/6] Calculate randomized treatment effects", flush=True)
    ate_records = []
    for outcome in OUTCOMES:
        for treatment in TREATMENTS:
            ate_records.append(ate_with_ci(df, treatment, outcome))
    ate = pd.DataFrame(ate_records)
    ate.to_csv(REPORT_DIR / "average_treatment_effects.csv", index=False)

    print("[3/6] Validation model comparison (outcome=visit and conversion)", flush=True)
    validation_records, validation_curves = [], {}
    validation_winners = {}
    for outcome in ["visit", "conversion"]:
        for treatment in TREATMENTS:
            for model_name in MODEL_NAMES:
                print(f"  Validation: {outcome} | {treatment} | {model_name}", flush=True)
                model, eval_pair, uplift = _fit_predict(
                    model_name, treatment, train, validation, outcome
                )
                y = eval_pair[outcome].to_numpy()
                w = (eval_pair.segment.to_numpy() == treatment).astype(int)
                metrics, curve = uplift_metrics(y, w, uplift)
                row = {"outcome": outcome, "treatment": treatment, "model": model_name, **metrics}
                validation_records.append(row)
                validation_curves[(outcome, treatment, model_name)] = curve
            choices = [r for r in validation_records if r["outcome"] == outcome and r["treatment"] == treatment]
            validation_winners[(outcome, treatment)] = max(choices, key=lambda r: r["qini_coefficient"])["model"]
    val_frame = pd.DataFrame(validation_records)
    val_frame.to_csv(REPORT_DIR / "validation_model_comparison.csv", index=False)
    (MODEL_DIR / "selected_models.json").write_text(
        json.dumps({f"{o}|{t}": m for (o, t), m in validation_winners.items()}, indent=2),
        encoding="utf-8"
    )

    print("[4/6] Refit selected models on train + validation and evaluate held-out test", flush=True)
    trainval = pd.concat([train, validation], ignore_index=True)
    test_records, test_curves, selected_models = [], {}, {}
    for outcome in ["visit", "conversion"]:
        for treatment in TREATMENTS:
            pair_test = test[test.segment.isin([CONTROL, treatment])].copy()
            for model_name in MODEL_NAMES:
                print(f"  Test: {outcome} | {treatment} | {model_name}", flush=True)
                model, eval_pair, uplift = _fit_predict(
                    model_name, treatment, trainval, pair_test, outcome
                )
                y = eval_pair[outcome].to_numpy()
                w = (eval_pair.segment.to_numpy() == treatment).astype(int)
                metrics, curve = uplift_metrics(y, w, uplift)
                row = {"outcome": outcome, "treatment": treatment, "model": model_name, **metrics}
                test_records.append(row)
                test_curves[(outcome, treatment, model_name)] = curve
                if model_name == validation_winners[(outcome, treatment)]:
                    selected_models[(outcome, treatment)] = model
                    joblib.dump(model, MODEL_DIR / f"{outcome}_{'mens' if treatment == 'Mens E-Mail' else 'womens'}_uplift_model.joblib", compress=3)
                    pair_test = eval_pair.copy()
                    pair_test["predicted_uplift"] = uplift
                    pair_test.to_csv(REPORT_DIR / f"test_scored_{outcome}_{'mens' if treatment == 'Mens E-Mail' else 'womens'}.csv", index=False)

    test_frame = pd.DataFrame(test_records)
    test_frame.to_csv(REPORT_DIR / "test_model_comparison.csv", index=False)

    print("[5/6] Spend-uplift scenarios and subgroup analysis", flush=True)
    spend_models = {}
    budget_frames = []
    subgroup_frames = []
    for treatment in TREATMENTS:
        pair_test = test[test.segment.isin([CONTROL, treatment])].copy()
        model_bundle, spend_uplift = _spend_uplift_model(trainval, pair_test, treatment)
        label = "mens" if treatment == "Mens E-Mail" else "womens"
        joblib.dump(model_bundle, MODEL_DIR / f"spend_{label}_t_learner.joblib", compress=3)
        spend_models[treatment] = model_bundle
        budget = budget_scenario(pair_test, spend_uplift, contact_cost=0.05)
        budget.insert(0, "treatment", treatment)
        budget_frames.append(budget)
        sub = evaluate_subgroups(test, treatment, "visit")
        subgroup_frames.append(sub)
    pd.concat(budget_frames, ignore_index=True).to_csv(REPORT_DIR / "budget_scenarios.csv", index=False)
    pd.concat(subgroup_frames, ignore_index=True).to_csv(REPORT_DIR / "subgroup_effects_visit.csv", index=False)

    print("[6/6] Generate plots and project report", flush=True)
    create_all_plots()
    budget_summary = pd.read_csv(REPORT_DIR / "budget_scenarios.csv").to_dict(orient="records")
    subgroup_summary = pd.read_csv(REPORT_DIR / "subgroup_effects_visit.csv").to_dict(orient="records")
    result = {
        "project": "Marketing Campaign Uplift Modelling",
        "dataset_rows": int(len(df)),
        "data_quality": quality,
        "arm_counts": quality["treatment_groups"],
        "budget_scenarios": budget_summary,
        "subgroup_effects_visit": subgroup_summary,
        "split": split_info,
        "primary_outcome": PRIMARY_OUTCOME,
        "validation_winners": {f"{o} | {t}": m for (o, t), m in validation_winners.items()},
        "test_metrics": test_records,
        "average_treatment_effects": ate_records,
        "experimental_design": "Randomized three-arm email experiment; each campaign is compared separately against No E-Mail control.",
        "feature_guardrail": "Only pre-treatment covariates are predictors; segment is used as treatment assignment, not as a customer feature for T/X learners.",
        "limitations": [
            "This is one historical randomized experiment, not a deployment population sample.",
            "Individual treatment effects are not directly observable; uplift models estimate conditional effects from counterfactual outcomes.",
            "Conversion events are relatively rare, so subgroup-level conversion estimates are noisy.",
            "Budget scenarios assume a stated per-contact cost and use spend as a revenue proxy, not profit.",
            "No treatment delivery cost, margin, long-term retention or repeated-campaign effects are supplied.",
        ]
    }
    (REPORT_DIR / "project_results.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


if __name__ == "__main__":
    out = run_pipeline()
    print(json.dumps({
        "dataset_rows": out["dataset_rows"],
        "validation_winners": out["validation_winners"],
        "test_metrics": out["test_metrics"]
    }, indent=2))

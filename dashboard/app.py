"""Streamlit interface for randomized email campaign uplift analysis."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
from src.config import ROOT, REPORT_DIR, FIGURE_DIR, MODEL_DIR, PROCESSED_DIR, FEATURES, TREATMENTS

st.set_page_config(page_title="Campaign Uplift Optimiser", page_icon="📈", layout="wide")
st.title("📈 Marketing Campaign Uplift Modelling")
st.caption("Hillstrom randomized email experiment | Incremental response modelling")
st.warning(
    "Uplift scores estimate heterogeneous treatment effects from randomized assignment. "
    "They are not directly observed individual causal effects. Budget scenarios use spend as a revenue proxy, "
    "not profit, and require an explicit contact-cost assumption."
)

results_path = REPORT_DIR / "project_results.json"
ate_path = REPORT_DIR / "average_treatment_effects.csv"
val_path = REPORT_DIR / "validation_model_comparison.csv"
test_path = REPORT_DIR / "test_model_comparison.csv"
clean_path = PROCESSED_DIR / "hillstrom_clean.csv"
budget_path = REPORT_DIR / "budget_scenarios.csv"
missing = [str(p.relative_to(ROOT)) for p in [results_path,ate_path,val_path,test_path,clean_path] if not p.exists()]
if missing:
    st.error("Project outputs are missing. Run `python run_project.py` from the project root first.")
    st.write(missing)
    st.stop()

results = json.loads(results_path.read_text(encoding="utf-8"))
ate = pd.read_csv(ate_path)
validation = pd.read_csv(val_path)
test = pd.read_csv(test_path)
data = pd.read_csv(clean_path, low_memory=False)

st.sidebar.header("Campaign comparison")
treatment = st.sidebar.selectbox("Email campaign", TREATMENTS)
outcome = st.sidebar.selectbox("Outcome", ["visit","conversion"], format_func=lambda x: {
    "visit":"Website visit", "conversion":"Purchase conversion"
}[x])
campaign_label = "men's email" if treatment == "Mens E-Mail" else "women's email"

# Randomized treatment effects
row = ate[(ate.treatment == treatment) & (ate.outcome == outcome)].iloc[0]
a,b,c,d = st.columns(4)
a.metric("Treatment effect", f"{row.effect:+.3%}")
b.metric("95% CI lower", f"{row.ci_low:+.3%}")
c.metric("95% CI upper", f"{row.ci_high:+.3%}")
d.metric("Two-sided p-value", f"{row.p_value:.4f}")

st.subheader("Randomized experiment: treatment vs control")
st.caption(f"{treatment} compared with No E-Mail for {outcome}.")
plot_data = data.groupby("segment").agg(
    customers=("segment","size"), outcome_rate=(outcome,"mean")
).reset_index()
plot_data = plot_data[plot_data.segment.isin(["No E-Mail",treatment])]
col1,col2 = st.columns(2)
with col1:
    st.plotly_chart(px.bar(plot_data, x="segment", y="outcome_rate", color="segment",
                           title=f"{outcome.title()} rate by experiment arm",
                           labels={"outcome_rate":f"{outcome.title()} rate","segment":"Randomized arm"}),
                    use_container_width=True)
with col2:
    st.plotly_chart(px.bar(ate[ate.outcome == outcome], x="treatment", y="effect", color="treatment",
                           error_y=ate[ate.outcome == outcome].ci_high - ate[ate.outcome == outcome].effect,
                           error_y_minus=ate[ate.outcome == outcome].effect - ate[ate.outcome == outcome].ci_low,
                           title=f"Average treatment effect vs no-email control",
                           labels={"effect":"Absolute effect","treatment":"Campaign"}),
                    use_container_width=True)

st.subheader("Uplift model comparison")
val_campaign = validation[(validation.outcome == outcome) & (validation.treatment == treatment)].copy()
test_campaign = test[(test.outcome == outcome) & (test.treatment == treatment)].copy()
if not val_campaign.empty:
    winner = val_campaign.sort_values("qini_coefficient", ascending=False).iloc[0]
    st.info(f"Selected on validation Qini: **{winner.model}**. Validation choice is made before looking at the held-out test metrics.")
    m1,m2,m3 = st.columns(3)
    m1.metric("Validation Qini", f"{winner.qini_coefficient:.4f}")
    m2.metric("Validation AUUC", f"{winner.auuc:.4f}")
    m3.metric("Validation uplift @ top 20%", f"{winner.uplift_at_20pct:.3%}")
if not test_campaign.empty:
    st.plotly_chart(px.bar(test_campaign.sort_values("qini_coefficient"), x="qini_coefficient", y="model",
                           orientation="h", title="Held-out test Qini comparison",
                           labels={"qini_coefficient":"Qini coefficient","model":"Model"}),
                    use_container_width=True)
    st.dataframe(test_campaign.sort_values("qini_coefficient", ascending=False),
                 use_container_width=True, hide_index=True)

fig_key = f"uplift_curve_{outcome}_{'mens' if treatment == TREATMENTS[0] else 'womens'}.png"
fig_path = FIGURE_DIR / fig_key
if fig_path.exists():
    st.image(str(fig_path), caption="Selected model's held-out Qini-style curve against random ranking.")

st.subheader("Customer-level uplift simulator")
st.write("Enter a customer's **pre-campaign** attributes. The model estimates expected visit/conversion probability difference between sending this campaign and sending no email.")
model_key = f"{outcome}_{'mens' if treatment == TREATMENTS[0] else 'womens'}_uplift_model.joblib"
model_path = MODEL_DIR / model_key
if model_path.exists():
    model = joblib.load(model_path)
    with st.form("customer_profile"):
        c1,c2,c3 = st.columns(3)
        with c1:
            recency = st.slider("Months since last purchase",1,12,6)
            history = st.number_input("Historical spend", min_value=0.0, max_value=5000.0, value=250.0, step=10.0)
            history_segment = st.selectbox("Historical spend segment", sorted(data.history_segment.unique()))
        with c2:
            mens = st.selectbox("Previously purchased men's merchandise", [0,1])
            womens = st.selectbox("Previously purchased women's merchandise", [0,1])
            newbie = st.selectbox("New customer", [0,1])
        with c3:
            zip_code = st.selectbox("Area", sorted(data.zip_code.unique()))
            channel = st.selectbox("Acquisition channel", sorted(data.channel.unique()))
        submitted = st.form_submit_button("Estimate incremental response")
    if submitted:
        profile = pd.DataFrame([{
            "recency":recency,"history":history,"history_segment":history_segment,
            "mens":mens,"womens":womens,"newbie":newbie,"zip_code":zip_code,"channel":channel
        }], columns=FEATURES)
        uplift_value = float(model.predict_uplift(profile)[0])
        st.metric(f"Estimated incremental {outcome} probability", f"{uplift_value:+.2%}")
        if uplift_value > 0:
            st.success("The model estimates a positive incremental response for this customer.")
        else:
            st.warning("The model does not estimate a positive incremental response for this customer.")
        st.caption("This is a model-based conditional estimate with uncertainty; do not interpret one customer's score as a directly observed causal effect.")
else:
    st.info("Run the pipeline to generate the selected model artifact.")

st.subheader("Budget targeting scenario")
if budget_path.exists():
    budgets = pd.read_csv(budget_path)
    budgets = budgets[budgets.treatment == treatment]
    st.dataframe(budgets, use_container_width=True, hide_index=True)
    st.caption("Baseline assumption: $0.05 per email contact. Scenario estimates incremental spend in model-ranked groups from randomized holdout observations. Spend is not profit; margins and actual delivery costs were not supplied.")
else:
    st.info("Budget scenarios appear after running the full pipeline.")

st.subheader("Subgroup treatment effects")
subgroup_path = REPORT_DIR / "subgroup_effects_visit.csv"
if subgroup_path.exists():
    subgroup_data = pd.read_csv(subgroup_path)
    selected_subgroups = subgroup_data[
        (subgroup_data.treatment == treatment) & (subgroup_data.outcome == "visit")
    ].sort_values("effect", ascending=False)
    st.dataframe(
        selected_subgroups[["feature","level","n_treatment","n_control","effect","ci_low","ci_high","p_value"]],
        use_container_width=True, hide_index=True
    )
    st.caption("Exploratory subgroup estimates on the randomized test set. Small segments are suppressed by a minimum arm-count rule; multiple comparisons and interval uncertainty still matter.")
else:
    st.info("Subgroup effect results appear after running the full pipeline.")

with st.expander("Methodology and limitations"):
    st.markdown("""
    - The experiment is randomized into Men's Email, Women's Email and No Email.
    - Each campaign is evaluated separately against No Email; the two campaign arms are not collapsed into one treatment.
    - Predictors are pre-treatment covariates only: recency, historical spend, history segment, previous product categories, zip group, new-customer flag and acquisition channel.
    - `segment`, `visit`, `conversion` and `spend` are not predictor features.
    - Train/validation/test splits are stratified by treatment arm. The source data has no event timestamp suitable for a time split.
    - Qini/AUUC and top-ranked uplift are evaluated on a held-out randomized sample.
    - Conversion is rare; subgroup conversion effects have wide uncertainty.
    - Per-customer treatment effects are counterfactual estimates, not individually observed facts.
    - Budget examples are scenario analysis, not an experimentally validated campaign policy.
    """)
st.caption("Dataset: Hillstrom MineThatData Email Marketing Experiment. See README.md and data/README.md.")

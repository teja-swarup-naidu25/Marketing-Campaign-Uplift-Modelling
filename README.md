# Marketing Campaign Uplift Modelling

**Hillstrom email experiment · Causal ML · S/T/X-Learners · Qini/AUUC · Streamlit**

An end-to-end project estimating which customers are more likely to respond *because* they receive a specific email campaign, compared with no email. It uses the randomized three-arm Hillstrom / MineThatData experiment (64,000 observations).

## Experiment

| Arm | Customers |
|---|---:|
| No E-Mail (control) | 21,306 |
| Mens E-Mail | 21,307 |
| Womens E-Mail | 21,387 |

The main outcome is website visit; conversion and spend per assigned customer are secondary outcomes. The supplied source has no unique customer ID. Exact duplicate records are retained rather than deduplicated.

## Average treatment effects

Treatment-minus-control differences on the full randomized sample:

| Campaign vs control | Outcome | Absolute effect | 95% CI |
|---|---|---:|---:|
| Mens E-Mail | Visit | +7.66 percentage points | +7.00 to +8.32 pp |
| Womens E-Mail | Visit | +4.52 percentage points | +3.89 to +5.16 pp |
| Mens E-Mail | Conversion | +0.681 percentage points | +0.500 to +0.861 pp |
| Womens E-Mail | Conversion | +0.311 percentage points | +0.150 to +0.472 pp |
| Mens E-Mail | Spend/customer | +$0.770 | +$0.485 to +$1.055 |
| Womens E-Mail | Spend/customer | +$0.424 | +$0.169 to +$0.680 |

These are experiment-level average effects, not customer-level uplift predictions.

## Modelling and evaluation

Each email arm is compared separately with the shared no-email control. Implemented approaches:
- S-Learner (Logistic Regression)
- T-Learner (Logistic Regression)
- T-Learner (Random Forest)
- X-Learner with Random Forest effect models

The data is randomly split, stratified by assignment arm (60% train / 20% validation / 20% test). Model selection uses validation Qini; selected models are refit on train + validation and evaluated on a held-out test set.

| Outcome | Campaign | Selected model | Test AUUC | Test Qini | Uplift@20% |
|---|---|---|---:|---:|---:|
| Visit | Mens | T-Learner Random Forest | 162.80 | 3.35 | +8.52 pp |
| Visit | Womens | T-Learner Logistic Regression | 145.26 | 41.58 | +7.93 pp |
| Conversion | Mens | S-Learner Logistic Regression | 12.56 | 2.06 | +0.89 pp |
| Conversion | Womens | T-Learner Random Forest | 0.24 | -1.70 | -0.16 pp |

The women's conversion ranking is weak on the held-out test set. Conversion is rare, so individual-level conversion uplift is difficult to estimate reliably. Do not treat predicted uplift as a verified individual causal effect.

## Repository structure

- `src/`: data preparation, estimators, evaluation, plots and pipeline
- `notebooks/`: five walkthrough notebooks from inspection to campaign decisions
- `dashboard/app.py`: Streamlit dashboard
- `docs/`: methodology, experiment card, results snapshot and deployment notes
- `tests/`: unit tests
- `raw_data/`, `processed/`, `models/`, `outputs/`: generated/local assets; excluded from Git by default

## Setup (Windows PowerShell)

1. Download the Hillstrom CSV from [MineThatData](http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv) and save it as `raw_data/hillstrom.csv`.
2. From the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_project.py
python -m streamlit run dashboard/app.py
```

Run tests with:

```powershell
python -m unittest discover -s tests -v
```

## Important limitations

- Spend is gross spend, not profit. The budget scenario's $0.05 email contact cost is an assumption, not a measured cost.
- No margin, customer lifetime value, long-term retention or repeat-campaign effects are provided.
- The original experiment is historical; results may not transport to a different audience or business.
- Validate any model-ranked targeting policy in a new randomized experiment before production use.

See `docs/METHODOLOGY.md` for implementation details and `docs/RESULTS_SNAPSHOT.md` for the reported metrics. Dataset attribution: Kevin Hillstrom / MineThatData. The MIT licence applies to this project's code, not automatically to the third-party dataset.

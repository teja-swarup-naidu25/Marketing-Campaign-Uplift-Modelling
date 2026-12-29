# Results snapshot

- Dataset rows: 64,000; three randomized experiment arms.
- Exact duplicate rows: 6,562; retained because no customer identifier is supplied.
- Train/validation/test: 38,400 / 12,800 / 12,800, stratified by assignment arm.
- Maximum absolute pre-treatment standardized mean difference: 0.0164 (Mens Email vs control), 0.0143 (Womens Email vs control).

## Full-sample randomized ATEs

| Treatment vs control | Outcome | Absolute effect | 95% CI |
|---|---|---:|---:|
| Mens E-Mail | Visit | +7.659 pp | +6.995 to +8.323 pp |
| Womens E-Mail | Visit | +4.523 pp | +3.889 to +5.157 pp |
| Mens E-Mail | Conversion | +0.681 pp | +0.500 to +0.861 pp |
| Womens E-Mail | Conversion | +0.311 pp | +0.150 to +0.472 pp |
| Mens E-Mail | Spend/customer | +$0.770 | +$0.485 to +$1.055 |
| Womens E-Mail | Spend/customer | +$0.424 | +$0.169 to +$0.680 |

## Selected models (validation Qini) and held-out test

| Outcome | Campaign | Selected model | AUUC | Qini | Uplift@20% |
|---|---|---|---:|---:|---:|
| Visit | Mens | T-Learner Random Forest | 162.80 | 3.35 | +8.52 pp |
| Visit | Womens | T-Learner Logistic Regression | 145.26 | 41.58 | +7.93 pp |
| Conversion | Mens | S-Learner Logistic Regression | 12.56 | 2.06 | +0.89 pp |
| Conversion | Womens | T-Learner Random Forest | 0.24 | -1.70 | -0.16 pp |

Conversion-uplift ranking is weak for the women's campaign in the held-out test set. Do not interpret average effects as proof of individual customer treatment response.

Budget scenarios use spend as gross revenue and assume a $0.05 contact cost; they are not profit or a guaranteed return.

# Methodology

## Why uplift modelling?

Ordinary response classification predicts who is likely to visit or buy. Uplift modelling instead estimates the incremental change caused by assigning an intervention relative to a control condition. A customer with a high baseline response probability is not necessarily someone whose behaviour changes because of an email.

## Randomized experiment

The dataset contains randomized assignment to men's email, women's email or no email. Each campaign is treated as a separate binary comparison against the shared no-email control group. The two email arms are never combined into one generic treatment.

## Features and outcomes

Pre-treatment features: recency, historical spend, history spend segment, previous men's/women's product purchases, ZIP group, new-customer indicator and acquisition channel.

Outcomes:
- Primary: website visit.
- Secondary: purchase conversion.
- Business value: spend per assigned customer.

Treatment assignment and outcomes are excluded from the predictor features. The campaign indicator is added only inside the S-learner to represent the intervention.

## Model families

- S-Learner: one outcome model receives treatment assignment as an additional categorical feature; treatment and control potential outcomes are predicted by toggling this feature.
- T-Learner: separate outcome models are fitted for treatment and control; uplift is the difference in predictions.
- X-Learner: treatment/control models impute counterfactual outcomes for each observed arm, fit separate treatment-effect models, then blend them using the randomized treatment propensity.
- Random Forest T-Learner: non-linear separate treatment/control outcome models.

These meta-learners estimate conditional average treatment effects; they do not reveal an individual's unobservable pair of potential outcomes.

## Evaluation protocol

The dataset does not contain a suitable event timestamp for a chronological holdout. We use a reproducible random split stratified by experimental arm: 60% training, 20% validation and 20% test. Model selection uses validation Qini coefficient. The selected model is refitted on train + validation before final evaluation on the untouched test set.

Evaluation:
- Qini-style cumulative incremental response curve.
- AUUC (area under the cumulative uplift curve).
- Qini coefficient (area above a random-ranking diagonal).
- Uplift at the top 10%, 20%, 30% and 50% ranked customers.
- Average treatment effect with normal-approximation 95% confidence interval.

Qini/AUUC estimates can be noisy and depend on curve convention. The implementation and formulas are documented in `src/evaluation.py`.

## Budget scenario

A separate T-learner estimates incremental spend per customer. The model ranks customers by predicted incremental spend. The report estimates observed incremental spend among randomized treatment/control customers within top-ranked test prefixes and subtracts an explicitly assumed contact cost of $0.05 per targeted customer.

Spend is not profit. Gross margin, treatment delivery cost, customer lifetime value and longer-term effects are not provided, so the calculation is scenario analysis rather than a complete ROI model.

## Limitations

- Single historical experiment; external validity to other brands, time periods and populations is unknown.
- Conversion is rare and subgroup conversion effects can be imprecise.
- Conditional treatment effects are model estimates, not directly observed labels.
- No repeat-mailing, email-open, margin, or customer lifetime outcome is available.
- The customer-level uplift simulator should be used as an educational decision aid, not an automatic deployment policy.

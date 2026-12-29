# Experiment and model card

## Experimental source
Hillstrom / MineThatData randomized email experiment. The source file contains 64,000 customer observations and three assignment groups: Men's Email, Women's Email, and No Email control.

## Assignment and estimands
The project estimates intention-to-treat (ITT) effects of assigning each email campaign versus assigning no email. The two campaign comparisons are conducted separately with the shared control group. Primary estimand: difference in mean website-visit probability. Secondary estimands: purchase conversion and mean spend per assigned customer.

## Baseline balance
Measured pre-treatment covariates were checked with standardized mean differences. Maximum absolute SMD: 0.0164 for Men's Email versus control and 0.0143 for Women's Email versus control. The dataset does not expose a customer identifier; 6,562 exact duplicate rows are retained as potentially distinct people with identical recorded attributes/outcomes.

## Model inputs
Recency, prior spending, prior spending segment, historical men's/women's purchase flags, zip group, new-customer indicator and acquisition channel. Post-treatment outcomes and assignment labels are excluded from ordinary feature inputs. Treatment assignment is added only as the intervention indicator in the S-Learner.

## Split and validation
A reproducible random stratified split by assignment arm: 60% training, 20% validation, 20% test. The source has no time field suitable for chronological validation. The winner is selected on validation Qini, then refit on training plus validation before test evaluation.

## Target populations
The observed dataset participants and their historical campaign context. No guarantee of transfer to a new brand, product, email design, campaign date or customer population.

## Model use risks
- Uplift estimates are conditional averages; the two potential outcomes for an individual cannot both be observed.
- Conversion is rare; subgroup and conversion-uplift ranking estimates can be noisy.
- Spend is gross spend, not profit or contribution margin.
- The $0.05 email cost in the scenario is an assumed input, not an observed value.
- A treatment policy should be validated with a new randomized experiment before operational use.

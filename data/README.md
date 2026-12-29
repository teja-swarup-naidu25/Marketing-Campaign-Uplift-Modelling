# Dataset source — Hillstrom Email Marketing Experiment

This project uses the **MineThatData Email Analytics and Data Mining Challenge** dataset created by Kevin Hillstrom.

Source:
- Original dataset: http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv
- Project mirror used for download: https://github.com/W-Tran/uplift-modelling/tree/master/data/hillstrom

Place the downloaded file in `raw_data/hillstrom.csv`. The uploaded source file may have a `.txt` extension despite containing comma-separated values; rename it to `hillstrom.csv`.

## Experiment design

64,000 customers were randomly assigned to one of three groups:
- Mens E-Mail
- Womens E-Mail
- No E-Mail (control)

The file contains 12 columns:
`recency`, `history_segment`, `history`, `mens`, `womens`, `zip_code`, `newbie`, `channel`, `segment`, `visit`, `conversion`, `spend`.

## Treatment and outcome definition

Each email campaign is analysed separately:
- Mens E-Mail vs No E-Mail
- Womens E-Mail vs No E-Mail

Primary outcome: `visit` (website visit during the experiment observation window).
Secondary outcome: `conversion` (purchase conversion).
Business outcome: `spend` (customer spend, including zero for non-buyers).

Only pre-treatment customer attributes are used as model features. Treatment assignment `segment` and all post-treatment outcomes (`visit`, `conversion`, `spend`) are never used as customer predictors.

## Use and attribution

This is a historical educational/business analytics dataset. Preserve attribution to Kevin Hillstrom / MineThatData and cite the original challenge when reusing it. The dataset itself is separate from the MIT licence applying to this repository's code. Check the source's terms before commercial use or redistribution.

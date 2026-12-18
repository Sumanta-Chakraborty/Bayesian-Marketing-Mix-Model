# Data

`mmm_dataset.csv`: "MMM Dataset" by nafees2006 on Kaggle
(https://www.kaggle.com/datasets/nafees2006/mmm-dataset), released under a
CC0 public domain licence.

- 209 weekly rows, 3 January 2022 to 29 December 2025. Dates are day-first (dd-mm-yyyy).
- Synthetic data designed to resemble realistic marketing and sales behaviour.
- Currency is not specified; sales and spend are assumed to be in the same unit.

| Column | Description |
| --- | --- |
| date | Week start date |
| holiday | 1 if the week contains a holiday or special event |
| sales_promotion | Normal, Coupons, BOGO or Flash Sale |
| competitor_spend | Estimated competitor advertising spend |
| instagram_spend ... ott_spend | Weekly spend on 7 channels; blank means the channel was off |
| sales | Weekly sales (target) |

Known gaps: sales missing for 3 weeks and competitor spend for 9 weeks; one
unexplained outlier week (25 July 2022, about double normal sales).

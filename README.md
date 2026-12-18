# Bayesian Marketing Mix Model

**How should a weekly media budget be split across seven advertising channels?**

This project builds a Bayesian marketing mix model (MMM) in **PyMC** on four years of weekly sales and media-spend data. It estimates how much each channel contributes to sales, the return on ad spend (ROAS) for each channel with 95% credible intervals, and a better allocation of the same budget.

![ROAS by channel](outputs/3_roas_by_channel.png)

## Key findings

- **Every channel returns more in sales than it costs.** Paid media generated an estimated 471 million of sales from 52.3 million of spend over 209 weeks: an overall ROAS of **9.0**.
- **Instagram and Google Ads drive 56% of media-driven sales**, both with a ROAS of about 11.3.
- **Instagram is close to saturation.** Its average ROAS is 11.3, but the next unit of spend returns only **3.5** (marginal ROAS).
- **TV, OTT and influencer have headroom**, with marginal ROAS of 5.7 to 6.1.
- **YouTube has the weakest return** (ROAS 3.6). Newspaper has the highest point estimate (16.4), but on very small spend and with the widest interval.
- **Recommended reallocation at the same total budget:** cut YouTube (−50%), Instagram (−12%) and Google Ads (−3%); increase TV (+24%), OTT (+18%), influencer (+13%) and newspaper (+50%, as a test). Expected uplift in media-driven sales: **+1.9% over 12 weeks**, with a **97% probability** that the new mix beats the current one.

![Recommended budget shift](outputs/5_budget_change.png)

All money values are in the dataset's own currency units, which the source does not name. Sales and spend are assumed to be in the same unit.

## Data

Weekly data from 3 January 2022 to 29 December 2025 (209 weeks), from the Kaggle [MMM Dataset](https://www.kaggle.com/datasets/nafees2006/mmm-dataset) (CC0 public domain). The dataset is **synthetic**, designed to resemble realistic marketing behaviour, so this project demonstrates method rather than real-world findings.

| Variable | Role |
| --- | --- |
| `sales` | Target |
| Spend on Instagram, Google Ads, TV, YouTube, newspaper, influencer, OTT | Media channels |
| `competitor_spend`, `sales_promotion`, `holiday` | Controls |

Data preparation: blank spend set to 0 (channel off); 3 missing sales weeks and 9 missing competitor-spend weeks interpolated; promotions one-hot encoded against a normal week; month indicators with January as the baseline; competitor spend standardised; a linear trend and an indicator for one unexplained outlier week (25 July 2022) added; spend and sales scaled by their maximum.

## Model

$$
\text{sales}_t = \text{intercept} + \sum_{m} \beta_m \, \text{sat}\big(\text{adstock}(x_{m,t};\,\alpha_m);\,\lambda_m\big) + \sum_{c} \gamma_c z_{c,t} + \varepsilon_t
$$

| Component | Specification | Prior |
| --- | --- | --- |
| Carry-over | Geometric adstock, up to 8 weeks, normalised weights | α ~ Beta(1, 3) |
| Diminishing returns | Logistic saturation (1 − e^(−λx)) / (1 + e^(−λx)) | λ ~ Gamma(3, 1) |
| Channel effect | Maximum weekly effect per channel | β ~ Half-Normal(7 × spend share) |
| Controls | Holiday, competitor spend, trend, outlier week, 3 promotion types, 11 months | γ ~ Normal(0, 0.2) |
| Baseline and noise | Intercept; Normal likelihood | Normal(0.5, 0.2); σ ~ Half-Normal(0.2) |

Sampled with NUTS (nutpie): 4 chains × 1,000 draws after 1,500 warm-up draws. Adstock and saturation follow the approach of Jin et al. (2017), *Bayesian Methods for Media Mix Modeling with Carryover and Shape Effects* (Google), as also used in Google's Meridian and PyMC-Marketing.

## Validation

| Check | Result |
| --- | --- |
| Divergences | 0 |
| Max R-hat | 1.007 (target below 1.01) |
| Min effective sample size | 780 (target above 400) |
| In-sample fit | R² 0.90, MAPE 3.6% |

The full parameter table (posterior mean, sd, 95% interval, R-hat and ESS for all 41 parameters) is in [`outputs/model_summary.csv`](outputs/model_summary.csv).

![Model fit](outputs/1_model_fit.png)

**Robustness checks**

- **Independent implementation.** The same model written from first principles in NumPy (custom adaptive Metropolis MCMC) gave the same channel ROAS to one decimal place and the same budget recommendation.
- **Seasonality specification.** Replacing month indicators with Fourier terms changed ROAS by 5% or less for the four largest channels.
- **Benchmark sanity check.** The channel ranking is broadly consistent with UK econometric benchmarks (Thinkbox *Profit Ability 2*), but ROAS levels are roughly twice the short-term benchmark (converted at an assumed 40% margin). This points to the main limitation below.

## Results

**Sales decomposition.** Each week's sales split into base sales and the contribution of each channel. Instagram and Google Ads do most of the work and take turns when one is switched off.

![Sales decomposition](outputs/2_sales_decomposition.png)

**ROAS by channel** (posterior mean and 95% credible interval)

| Channel | Share of media sales | ROAS | 95% interval | Marginal ROAS |
| --- | --- | --- | --- | --- |
| Google Ads | 29.0% | 11.3 | 9.9 – 12.8 | 4.7 |
| Instagram | 27.5% | 11.3 | 9.8 – 12.9 | 3.5 |
| OTT | 16.0% | 8.2 | 6.6 – 10.0 | 6.1 |
| TV | 11.1% | 6.7 | 4.5 – 9.1 | 5.7 |
| Influencer | 8.0% | 8.0 | 5.5 – 10.8 | 5.9 |
| YouTube | 4.6% | 3.6 | 1.2 – 6.5 | 3.2 |
| Newspaper | 3.7% | 16.4 | 7.4 – 27.8 | 12.9 |

**Response curves.** Expected weekly sales from each channel at a steady weekly spend. The dashed line marks current spend: Instagram and Google Ads sit on the flat part of their curves, while TV, OTT and influencer are still rising.

![Response curves](outputs/4_response_curves.png)

**Budget optimisation.** The optimiser maximises expected media-driven sales, averaged over the posterior, with the total weekly budget unchanged and each channel kept within 50% to 150% of its current spend and below its highest observed weekly spend. The gain over 12 weeks is +602,000 (95% interval −56,000 to +1,247,000), with a 97% probability of being positive.

**Budget scenarios.** Raising the total budget by 50% lifts media-driven sales by about 17%; the return on each extra slice of budget falls from about 7.0 to 3.3.

![Budget scenarios](outputs/6_budget_scenarios.png)

## Limitations

- **Synthetic data.** Findings illustrate the method; they are not evidence about real channels.
- **Very small baseline.** The model attributes about 97% of sales to media (visible as the thin grey band in the decomposition). In most businesses 50% to 80% of sales would happen without advertising, so ROAS is likely overstated. A stronger intercept prior, or calibration with lift tests, would address this.
- **In-sample validation only.** An out-of-sample test (fit 2022 to 2024, forecast 2025) is the natural next step.
- **Steady-spend optimisation.** The optimiser assumes even weekly spend, whereas the historical data was flighted.
- **ROAS, not profit.** The data has no margin information.

## Next steps

- Out-of-sample validation and prior sensitivity analysis
- Calibration with experiment results (lift tests)
- Comparison with Google's Meridian

## How to run

```bash
conda env create -f environment.yml
conda activate mmm
python bayesian_mmm.py
```

The script reads `data/mmm_dataset.csv` and writes 6 charts, 4 CSV tables (including `model_summary.csv`, with R-hat and ESS for every parameter) and `results_summary.txt` to `outputs/`. Sampling takes a few minutes. The code is split into 12 `# %%` steps (0 to 11); in Spyder, run the whole file with F5, then rerun single steps with Ctrl+Enter if needed.

## Repository structure

```
├── bayesian_mmm.py       The model: data preparation, PyMC model, checks, ROAS, budget optimisation
├── data/                 Input data and data notes
├── outputs/              Charts, tables, parameter summary and results summary
├── requirements.txt
└── environment.yml
```

## Author

Sumanta Chakraborty

Data: "MMM Dataset" by nafees2006 on Kaggle, CC0 public domain. Code licensed under MIT.

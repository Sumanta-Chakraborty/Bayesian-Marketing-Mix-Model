# -*- coding: utf-8 -*-
"""
Bayesian Marketing Mix Model (MMM) in PyMC
==========================================
Question: how should a weekly media budget be split across 7 channels?

Steps
  1. Load and prepare the data
  2. Build the model
  3. Fit the model (MCMC sampling)
  4. Check the model
  5. Model fit
  6. Sales decomposition
  7. ROAS by channel
  8. Response curves and marginal ROAS
  9. Budget optimisation
 10. Budget scenarios
 11. Save the results

Run in Spyder: press F5 for everything, or Ctrl+Enter to run one step at a time.
Data: Kaggle "MMM Dataset" (nafees2006/mmm-dataset), CC0 licence.
"""

# %% STEP 0: Settings
import os

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.optimize import minimize

# The data file sits in a "data" folder next to this script
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()
DATA_FILE = os.path.join(BASE_DIR, "data", "mmm_dataset.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_LAG = 8                  # advertising keeps working for up to 8 weeks
INTERVAL = 0.95              # credible interval shown in tables and charts
LOW = (1 - INTERVAL) / 2     # 2.5th percentile
HIGH = 1 - LOW               # 97.5th percentile
WEEKS_AHEAD = 12             # period used to measure the budget gain
SEED = 42

summary_lines = []           # results saved to a text file at the end


def report(text=""):
    """Print a line and keep it for the results file."""
    print(text)
    summary_lines.append(str(text))


def save_chart(file_name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, file_name), dpi=150)
    plt.show()


# %% STEP 1: Load and prepare the data
df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
df["date"] = pd.to_datetime(df["date"], dayfirst=True)     # dates are day-first
df = df.sort_values("date").reset_index(drop=True)

channels = {"instagram_spend": "Instagram", "google_ads_spend": "Google Ads",
            "tv_spend": "TV", "youtube_spend": "YouTube", "newspaper_spend": "Newspaper",
            "influencer_spend": "Influencer", "ott_spend": "OTT"}
spend_columns = list(channels.keys())
names = list(channels.values())

# Missing values
df[spend_columns] = df[spend_columns].fillna(0)            # blank spend = channel was off
df["sales"] = df["sales"].interpolate()                    # 3 missing weeks
df["competitor_spend"] = df["competitor_spend"].interpolate()   # 9 missing weeks

# Control variables: things other than advertising that affect sales
promotions = pd.get_dummies(df["sales_promotion"], prefix="promo", dtype=float)
promotions = promotions.drop(columns="promo_Normal")       # a normal week is the baseline
months = pd.get_dummies(df["date"].dt.month, prefix="month", dtype=float)
months = months.drop(columns="month_1")                    # January is the baseline
df["competitor"] = (df["competitor_spend"] - df["competitor_spend"].mean()) / df["competitor_spend"].std()
df["trend"] = np.linspace(0, 1, len(df))                   # slow growth or decline over time
df["outlier_week"] = (df["date"] == "2022-07-25").astype(float)   # one unexplained spike
controls = pd.concat([df[["holiday", "competitor", "trend", "outlier_week"]], promotions, months],
                     axis=1).astype(float)

# Scale spend and sales to 0-1 so one set of priors suits every channel
spend = df[spend_columns].to_numpy(float)                 # weeks x channels
spend_max = spend.max(axis=0)
x = spend / spend_max
sales = df["sales"].to_numpy(float)
sales_max = sales.max()
y = sales / sales_max
z = controls.to_numpy()

n_weeks, n_channels = x.shape

# For the carry-over effect, keep copies of spend shifted 0, 1, ... 7 weeks later
lagged_spend = np.zeros((MAX_LAG, n_weeks, n_channels))
for lag in range(MAX_LAG):
    lagged_spend[lag, lag:] = x[:n_weeks - lag]

# Channels with a bigger share of spend are allowed a bigger effect
spend_share = spend.sum(axis=0) / spend.sum()

print(f"{n_weeks} weeks, {n_channels} channels, {z.shape[1]} control variables")


# %% STEP 2: Build the model
with pm.Model(coords={"channel": names, "control": list(controls.columns)}) as model:
    # Priors
    intercept = pm.Normal("intercept", mu=0.5, sigma=0.2)              # baseline sales
    alpha = pm.Beta("alpha", alpha=1, beta=3, dims="channel")        # carry-over rate
    lam = pm.Gamma("lam", alpha=3, beta=1, dims="channel")           # how fast returns diminish
    beta = pm.HalfNormal("beta", sigma=n_channels * spend_share, dims="channel")  # channel effect
    gamma = pm.Normal("gamma", mu=0, sigma=0.2, dims="control")      # control effects
    sigma = pm.HalfNormal("sigma", sigma=0.2)                          # noise

    # Carry-over (geometric adstock): weights 1, alpha, alpha^2, ... scaled to add up to 1
    weights = alpha ** np.arange(MAX_LAG)[:, None]
    weights = weights / weights.sum(axis=0)
    adstock = (weights[:, None, :] * lagged_spend).sum(axis=0)

    # Diminishing returns (logistic saturation), then the size of each channel's effect
    saturation = (1 - pt.exp(-lam * adstock)) / (1 + pt.exp(-lam * adstock))
    contribution = pm.Deterministic("contribution", beta * saturation)

    # Expected sales = baseline + all channels + controls, plus random noise
    mu = pm.Deterministic("mu", intercept + contribution.sum(axis=1) + pt.dot(z, gamma))
    pm.Normal("sales", mu=mu, sigma=sigma, observed=y)


# %% STEP 3: Fit the model (4 chains of 1,000 draws each, after 1,500 warm-up draws)
with model:
    idata = pm.sample(draws=1000, tune=1500, chains=4, target_accept=0.9,
                      nuts_sampler="nutpie", random_seed=SEED)


# %% STEP 4: Check the model
summary = az.summary(idata, var_names=["intercept", "alpha", "lam", "beta", "gamma", "sigma"],
                     ci_prob=INTERVAL).round(3)
divergences = int(idata.sample_stats["diverging"].sum())
report("MODEL CHECKS")
report(f"  Divergences: {divergences} (want 0)")
report(f"  Max R-hat: {summary['r_hat'].max():.3f} (want below 1.01)")
report(f"  Min effective sample size: {summary['ess_bulk'].min():.0f} (want above 400)")


def get_draws(name):
    """All posterior draws of one variable, with the 4 chains joined together."""
    values = idata.posterior[name].values                    # chains x draws x ...
    return values.reshape(-1, *values.shape[2:])             # all draws x ...


contribution_draws = get_draws("contribution") * sales_max  # draws x weeks x channels
fitted_draws = get_draws("mu") * sales_max                   # draws x weeks
beta_draws = get_draws("beta")
lam_draws = get_draws("lam")


# %% STEP 5: Model fit
fitted = fitted_draws.mean(axis=0)
r_squared = 1 - ((sales - fitted) ** 2).sum() / ((sales - sales.mean()) ** 2).sum()
mape = np.mean(np.abs(sales - fitted) / sales)
report(f"  R-squared: {r_squared:.2f}   MAPE: {mape:.1%}")

plt.figure(figsize=(12, 4.5))
plt.fill_between(df["date"], np.quantile(fitted_draws, LOW, axis=0) / 1e6,
                 np.quantile(fitted_draws, HIGH, axis=0) / 1e6, alpha=0.3,
                 label=f"Model, {INTERVAL:.0%} interval")
plt.plot(df["date"], sales / 1e6, color="black", lw=1, label="Actual sales")
plt.plot(df["date"], fitted / 1e6, color="C0", lw=1.5, label="Model")
plt.title(f"Model fit: R² {r_squared:.2f}, MAPE {mape:.1%}")
plt.ylabel("Weekly sales (millions)")
plt.legend(loc="upper right", ncol=3, frameon=False)
save_chart("1_model_fit.png")


# %% STEP 6: Sales decomposition: how much of each week's sales came from each channel
media = contribution_draws.mean(axis=0)               # weeks x channels
base = fitted - media.sum(axis=1)                     # everything that is not media

plt.figure(figsize=(12, 5))
plt.stackplot(df["date"], base / 1e6, *(media.T / 1e6), labels=["Base"] + names,
              colors=["#d9d9d9"] + [f"C{j}" for j in range(n_channels)], alpha=0.85)
plt.plot(df["date"], sales / 1e6, color="black", lw=1, label="Actual sales")
plt.ylabel("Weekly sales (millions)")
plt.title("Sales decomposition: base sales and the contribution of each channel")
plt.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
save_chart("2_sales_decomposition.png")


# %% STEP 7: ROAS by channel
total_spend = spend.sum(axis=0)
total_driven = contribution_draws.sum(axis=1)                # draws x channels
roas_draws = total_driven / total_spend

roas = pd.DataFrame({
    "Total spend": total_spend,
    "Sales driven": total_driven.mean(axis=0),
    "Share of media sales": total_driven.mean(axis=0) / total_driven.mean(axis=0).sum(),
    "ROAS": roas_draws.mean(axis=0),
    "ROAS low": np.quantile(roas_draws, LOW, axis=0),
    "ROAS high": np.quantile(roas_draws, HIGH, axis=0),
}, index=names)

report()
report("ROAS BY CHANNEL")
report(f"  Media drives {total_driven.mean(axis=0).sum() / sales.sum():.0%} of sales; "
       f"overall ROAS {total_driven.mean(axis=0).sum() / total_spend.sum():.1f}")

order = roas.sort_values("ROAS").index
plt.figure(figsize=(8, 4.5))
for i, channel in enumerate(order):
    row = roas.loc[channel]
    plt.plot([row["ROAS low"], row["ROAS high"]], [i, i], color="C0", lw=3)
    plt.plot(row["ROAS"], i, "o", color="C0", ms=8)
    plt.text(row["ROAS high"] + 0.3, i, f"{row['ROAS']:.1f}", va="center")
plt.axvline(1, color="grey", ls="--", lw=1)
plt.yticks(range(len(order)), order)
plt.xlabel("Sales per unit of spend")
plt.title(f"ROAS by channel (mean and {INTERVAL:.0%} credible interval)")
save_chart("3_roas_by_channel.png")


# %% STEP 8: Response curves and marginal ROAS
def weekly_sales(weekly_spend):
    """Expected weekly sales from each channel for a steady weekly spend (one row per draw)."""
    e = np.exp(-lam_draws * weekly_spend / spend_max)
    return beta_draws * (1 - e) / (1 + e) * sales_max       # draws x channels


current = spend.mean(axis=0)                                 # average weekly spend per channel

# Marginal ROAS: extra sales from 1% more spend, per unit of that extra spend
extra = 0.01 * current
roas["Marginal ROAS"] = (weekly_sales(current + extra) - weekly_sales(current)).mean(axis=0) / extra
report(roas.round(2).to_string())

# Response curves: spend from 0 to 150% of each channel's highest week
fractions = np.linspace(0, 1.5, 50)
curves = np.array([weekly_sales(f * spend_max) for f in fractions])   # points x draws x channels

fig, axes = plt.subplots(2, 4, figsize=(14, 6.5))
for j, ax in enumerate(axes.flat[:n_channels]):
    level = fractions * spend_max[j] / 1e3
    ax.fill_between(level, np.quantile(curves[:, :, j], LOW, axis=1) / 1e3,
                    np.quantile(curves[:, :, j], HIGH, axis=1) / 1e3, alpha=0.3)
    ax.plot(level, np.median(curves[:, :, j], axis=1) / 1e3)
    ax.axvline(current[j] / 1e3, color="grey", ls="--", lw=1)
    ax.set_title(names[j])
    ax.set_xlabel("Weekly spend (thousands)")
axes[0, 0].set_ylabel("Weekly sales (thousands)")
axes[1, 0].set_ylabel("Weekly sales (thousands)")
axes.flat[-1].axis("off")
fig.suptitle(f"Response curves (median and {INTERVAL:.0%} interval; dashed line = current spend)")
save_chart("4_response_curves.png")


# %% STEP 9: Budget optimisation (same total budget, each channel 50% to 150% of today)
def expected_media_sales(weekly_spend):
    return weekly_sales(weekly_spend).sum(axis=1).mean()


budget = current.sum()
limits = [(0.5 * c, min(1.5 * c, m)) for c, m in zip(current, spend_max)]
result = minimize(lambda s: -expected_media_sales(s), current, method="SLSQP", bounds=limits,
                  constraints={"type": "eq", "fun": lambda s: s.sum() - budget})
new = result.x

allocation = pd.DataFrame({"Current weekly": current, "New weekly": new,
                           "Change %": (new / current - 1) * 100}, index=names)

# Gain in media-driven sales over 12 weeks, for every posterior draw
sales_now = weekly_sales(current).sum(axis=1) * WEEKS_AHEAD
sales_new = weekly_sales(new).sum(axis=1) * WEEKS_AHEAD
gain = sales_new - sales_now

report()
report("BUDGET OPTIMISATION")
report(allocation.round(0).to_string())
report(f"  Expected gain over {WEEKS_AHEAD} weeks: {gain.mean():,.0f} "
       f"({gain.mean() / sales_now.mean():.1%} more media-driven sales)")
report(f"  {INTERVAL:.0%} interval: {np.quantile(gain, LOW):,.0f} to {np.quantile(gain, HIGH):,.0f}")
report(f"  Probability the new mix is better: {(gain > 0).mean():.0%}")

# Chart: one bar per channel showing the recommended change
chart = allocation.sort_values("Change %")
colours = ["#2e7d32" if c > 0 else "#c62828" for c in chart["Change %"]]
plt.figure(figsize=(9, 4.5))
plt.barh(chart.index, chart["Change %"], color=colours)
plt.axvline(0, color="black", lw=0.8)
for i, (channel, row) in enumerate(chart.iterrows()):
    label = (f"{row['Change %']:+.0f}%  ({row['Current weekly'] / 1e3:.1f}k → "
             f"{row['New weekly'] / 1e3:.1f}k)")
    if row["Change %"] >= 0:
        plt.text(row["Change %"] + 1.5, i, label, va="center")
    else:
        plt.text(row["Change %"] - 1.5, i, label, va="center", ha="right")
plt.xlim(chart["Change %"].min() - 45, chart["Change %"].max() + 45)
plt.xlabel("Change in weekly spend (%)")
plt.title(f"Recommended budget shift (same total budget): "
          f"{gain.mean() / sales_now.mean():+.1%} expected media-driven sales")
save_chart("5_budget_change.png")


# %% STEP 10: Budget scenarios: what would a smaller or larger budget deliver?
scenarios = []
for factor in [0.6, 0.8, 1.0, 1.2, 1.5]:
    total = budget * factor
    best = minimize(lambda s: -expected_media_sales(s), current * factor, method="SLSQP",
                    bounds=[(0, m) for m in spend_max],
                    constraints={"type": "eq", "fun": lambda s: s.sum() - total})
    media_sales = expected_media_sales(best.x)
    scenarios.append([factor, total, media_sales, media_sales / total])
scenarios = pd.DataFrame(scenarios, columns=["Budget factor", "Weekly budget",
                                             "Weekly media sales", "ROAS"])
report()
report("BUDGET SCENARIOS (best mix at each budget)")
report(scenarios.round(2).to_string(index=False))

plt.figure(figsize=(8, 4.5))
plt.plot(scenarios["Weekly budget"] / 1e3, scenarios["Weekly media sales"] / 1e6, "o-")
for _, row in scenarios.iterrows():
    plt.annotate(f"ROAS {row['ROAS']:.1f}", (row["Weekly budget"] / 1e3, row["Weekly media sales"] / 1e6),
                 textcoords="offset points", xytext=(8, -14))
plt.axvline(budget / 1e3, color="grey", ls="--", lw=1)
plt.margins(x=0.08, y=0.12)
plt.xlabel("Total weekly budget (thousands)")
plt.ylabel("Weekly media-driven sales (millions)")
plt.title("Diminishing returns to total budget (dashed line = current budget)")
save_chart("6_budget_scenarios.png")


# %% STEP 11: Save the results
roas.to_csv(os.path.join(OUTPUT_DIR, "roas_by_channel.csv"))
allocation.to_csv(os.path.join(OUTPUT_DIR, "budget_allocation.csv"))
summary.to_csv(os.path.join(OUTPUT_DIR, "model_summary.csv"))   # every parameter: mean, sd, interval, R-hat, ESS
scenarios.to_csv(os.path.join(OUTPUT_DIR, "budget_scenarios.csv"), index=False)
with open(os.path.join(OUTPUT_DIR, "results_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines))
print(f"\nResults saved in {OUTPUT_DIR}")

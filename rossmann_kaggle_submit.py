#%%
# Rossmann Kaggle submission with sem_gen_ts_features
#   train.csv  : daily Sales per store until 2015-07-31
#   test.csv   : 2015-08-01 .. 2015-09-17 (48 days) WITHOUT Sales -> we forecast them
#   output     : submission.csv  (Id, Sales)  -> upload on Kaggle ("Late Submission")
#
# Because no Sales are known in the 48 test days, every feature must use values at least 48 days old:
# HORIZON = 48. The operator's checker enforces this (a lag of 1 or 7 days would be rejected).
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skrub
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from skrub import DataOp

import sempipes  # noqa: F401
from sempipes.operators.sem_gen_ts_features import parse_times, sem_gen_ts_features

if not hasattr(DataOp, "sem_gen_ts_features"):
    DataOp.sem_gen_ts_features = sem_gen_ts_features

# ============ SETTINGS ============
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"
STORE_FILE = "store.csv"      # None = don't use it
START = "2013-01-01"          # whole file: two full years -> the model sees Aug/Sep twice
HORIZON = 48                  # test.csv covers 48 days
VAL_DAYS = 48                 # last 48 days of train = our own check (same situation as Kaggle)
KNOWN_AHEAD = "auto"          # "auto" = the operator finds them (here: Open, Promo, StateHoliday, SchoolHoliday)
HOW_MANY = 15
FACTOR = 0.985                # RMSPE punishes over-forecasts more -> forecasts slightly lower (standard trick)
PROMPT = "Forecast the daily sales of each store."      # that's all: the operator adds the rest
# ==================================

#%%
# 1) load
train = pd.read_csv(TRAIN_FILE, low_memory=False)
test = pd.read_csv(TEST_FILE, low_memory=False)
for d in (train, test):
    d["Date"] = parse_times(d["Date"])[0].to_numpy()
    d["StateHoliday"] = d["StateHoliday"].astype(str)
test["Open"] = test["Open"].fillna(1)                 # a few rows have no value: treat as open
train = train[(train["Date"] >= START) & train["Store"].isin(test["Store"].unique())]
if STORE_FILE:
    stores = pd.read_csv(STORE_FILE)
    train, test = train.merge(stores, on="Store", how="left"), test.merge(stores, on="Store", how="left")
# test.csv has no Sales / Customers: add them as empty columns (the feature code expects them;
# with HORIZON=48 it may only use values >= 48 days old, which come from train)
test["Sales"], test["Customers"] = np.nan, np.nan
train = train.sort_values(["Store", "Date"]).reset_index(drop=True)
print(f"{train['Store'].nunique()} stores   train {train['Date'].min().date()} .. {train['Date'].max().date()}"
      f"   test {test['Date'].min().date()} .. {test['Date'].max().date()} ({test['Date'].nunique()} days)")


def build():
    data = skrub.var("data")
    y = data["Sales"].skb.mark_as_y()
    X = data.drop(columns=[]).skb.mark_as_X()          # keep Sales in X: lags need its past
    X = X.sem_gen_ts_features(nl_prompt=PROMPT, name="ts", target_col="Sales", time_col="Date",
                              group_col="Store", horizon=HORIZON, how_many=HOW_MANY, keep_target=False,
                              known_ahead_cols=KNOWN_AHEAD)
    X = X.skb.apply(skrub.TableVectorizer())
    # RMSPE judges RELATIVE errors -> learn log(Sales) instead of Sales (standard for this competition)
    model = TransformedTargetRegressor(HistGradientBoostingRegressor(max_iter=2000, learning_rate=0.05,
                                                                     random_state=0),
                                       func=np.log1p, inverse_func=np.expm1)
    return X.skb.apply(model, y=y)


def show_code(learner, label):
    gen = learner.find_fitted_estimator("ts")
    print(f"\n===== code written by the LLM ({label}) =====\n{gen.generated_code_}\n" + "=" * 50)
    with open(f"llm_code_{label}.py", "w", encoding="utf-8") as fh:
        fh.write(gen.generated_code_)


def rmspe(y, p):                                       # Kaggle's metric (days with Sales = 0 ignored)
    m = y > 0
    return float(np.sqrt(np.mean(((y[m] - p[m]) / y[m]) ** 2)))


#%%
# 2) our own check first: hide the last 48 days of train, forecast them like Kaggle would
cut = train["Date"].max() - pd.Timedelta(days=VAL_DAYS - 1)
fit_part, val_part = train[train["Date"] < cut], train[train["Date"] >= cut].copy()
pred = build()
learner = pred.skb.make_learner()
env = pred.skb.get_data()
env["data"] = fit_part
learner.fit(env)
show_code(learner, "own_check")

val_in = val_part.copy()
val_in["Sales"], val_in["Customers"] = np.nan, np.nan  # hidden, exactly like in test.csv
env["data"] = val_in.reset_index(drop=True)
p = np.where(val_part["Open"].to_numpy() == 0, 0, learner.predict(env) * FACTOR)
print(f"\nown check on {val_part['Date'].min().date()} .. {val_part['Date'].max().date()}:")
print(f"  RMSPE model: {rmspe(val_part['Sales'].to_numpy(), p):.4f}")
same_weeks_ago = train.groupby("Store")["Sales"].shift(49)[train["Date"] >= cut].to_numpy()   # 7 weeks ago
ok = ~np.isnan(same_weeks_ago)
print(f"  RMSPE 'same weekday 7 weeks ago': "
      f"{rmspe(val_part['Sales'].to_numpy()[ok], np.where(val_part['Open'].to_numpy()[ok] == 0, 0, same_weeks_ago[ok])):.4f}")

#%%
# 3) final model on ALL of train, then forecast test.csv
pred = build()
learner = pred.skb.make_learner()
env = pred.skb.get_data()
env["data"] = train
learner.fit(env)
show_code(learner, "final")

test_sorted = test.sort_values(["Store", "Date"]).reset_index(drop=True)
env["data"] = test_sorted.drop(columns="Id")           # Id is not a feature (train has no Id)
sales = learner.predict(env)
sales = np.where(test_sorted["Open"].to_numpy() == 0, 0, np.clip(sales, 0, None) * FACTOR)   # closed -> 0

sub = pd.DataFrame({"Id": test_sorted["Id"], "Sales": sales}).sort_values("Id")
sub.to_csv("submission.csv", index=False)
print(f"\nsaved submission.csv: {len(sub)} rows (Id, Sales)")

#%%
# 4) plot one store: last weeks of train + the forecast
STORE = int(test_sorted["Store"].iloc[0])
h = train[(train["Store"] == STORE) & (train["Date"] >= train["Date"].max() - pd.Timedelta(days=90))]
f = test_sorted.assign(Sales=sales)[test_sorted["Store"] == STORE]
plt.figure(figsize=(14, 5))
plt.plot(h["Date"], h["Sales"], label="real (train)", color="black", linewidth=1.2)
plt.plot(f["Date"], f["Sales"], label="forecast (test.csv)", color="tab:blue", linewidth=1.2)
plt.title(f"Rossmann store {STORE}: forecast for the Kaggle test period")
plt.xlabel("date"); plt.ylabel("Sales"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("submission_plot.png", dpi=150)
plt.show()

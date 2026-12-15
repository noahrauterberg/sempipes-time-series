# How well does SemPipes handle time series? Findings on Rossmann

December 2026.
Code and raw results live next to this file in `experiments/rossmann_store_sales/ts_eval/`.

## Short version

* Out of the box, SemPipes writes plain tabular features for time-series data.
  With a neutral prompt, 0 of 9 generated programs used a store's own history.
* SemPipes' check on generated code (`df.head(100)`) caught 4 of 13 broken programs.
  It misses code that reorders rows, which silently pairs features with the wrong target.
  One program that crashes on the full data ends a whole optimiser run.
* We expected non-temporal cross-validation to be the main problem.
  On Rossmann it was not: SemPipes' default `cv=5` ranked programs as well as a time-based split.
* The operator is stateless and never sees the target.
  Each of these costs about 0.01 RMSPE, measured directly.
* Despite all this, the default optimiser found features that beat our hand-written baseline.

## Setup

* **Data.** Kaggle Rossmann Store Sales, 100 stores sampled by store type, open days only.
  Training period 2013-01-01 to 2015-06-19 with 72,366 rows.
  Holdout is the last 6 weeks, 2015-06-20 to 2015-07-31, 3,624 rows.
  6 weeks matches Kaggle's 48-day forecast horizon.
* **Pipeline.** One `sem_gen_features` step, then `TableVectorizer` and
  `HistGradientBoostingRegressor` on `log1p(Sales)`.
* **Metric.** RMSPE, the Kaggle metric. Lower is better.
* **LLM.** `qwen3-coder-next` via AcademicCloud, temperature 0.4.
  E1 also has a run at 0.7.
* **Two prompts.** `neutral` asks for features that predict daily sales.
  `ts_hint` adds that each row is one store on one day and that we forecast 6 weeks ahead.

## What we tested

### E1: what the LLM sees

The operator puts the first 10 rows into the prompt.
In Kaggle's file order those are 10 stores on the same day, so the LLM never sees a sequence.
We generated code for 3 row orders and both prompts, 3 times each.

* `neutral`: 0 of 9 programs used store history, in every row order.
* `ts_hint`: 5 of 9 did.
* 3 of 18 programs came back empty.
  After 5 failed attempts SemPipes falls back to `return df` and only writes a log line.

### E2: does validation catch broken code?

We checked 36 programs on the full data and found 13 broken ones.
Then we ran each validation scheme over all 36.

| Validation scheme | Broken programs caught | Working programs rejected |
|---|---|---|
| SemPipes `head(100)`, Kaggle row order | 4 of 13 | 0 of 23 |
| SemPipes `head(100)`, sorted by store | 0 of 13 | 0 of 23 |
| 10 stores x 30 days, SemPipes checks | 4 of 13 | 0 of 23 |
| same, plus 3 extra checks | 13 of 13 | 0 of 23 |

The 3 extra checks: the output keeps the input index, at least one column gets added,
and the code also runs on a later slice of other stores on its own.

SemPipes only catches crashes.
Sorted by store, `head(100)` is a single store with no missing values, so even crashes pass.
In a smoke test, one such program crashed `optimise_colopro`.
`_evolve_operator` runs the code on the full data and has no error handling.

### E3: leakage and missing history

* 9 programs read future rows and 8 need past rows they won't have at prediction time.
  Typical cases:
  * `days_since_promo2_start` measured against the batch's latest date.
  * Store-age counters that restart at 0 on the holdout.
  * A one-hot `StateHoliday` that breaks because the holdout has no Christmas.
* Programs that reorder rows score RMSPE 0.50 on the holdout.
  A typical program scores 0.15.
* We left `Customers` in the data as a trap, since it is missing from Kaggle's test set.
  1 of 6 programs used it, even with the time-series hint.

### E4: does cross-validation rank programs like the future does?

We scored 52 programs under 3 CV schemes and on the holdout.
The table covers the 41 that run.
The last row compares the first 3 holdout weeks with the last 3.
That row is the best agreement we can expect from any scheme.

| Scheme | Spearman with holdout |
|---|---|
| SemPipes default, unshuffled 5-fold | 0.78 |
| Shuffled 5-fold | 0.83 |
| Time blocks, train on past and validate on the next 6 weeks | 0.73 |
| Holdout first half vs second half | 0.84 |

Every scheme reaches about the ceiling.
Within one optimiser run the 18 candidates differ by about 0.005 RMSPE.
At that size even the two holdout halves barely agree, with Spearman 0.36.
Late optimiser gains are noise, whatever CV it uses.

Our reading: random CV misleads on time series mostly through features built from the target.
SemPipes never gives the operator the target, and every Rossmann input is known in advance.
So that mechanism is mostly absent here.

### E5: optimiser with time-based CV

We ran the same optimiser twice, once with `cv=5` and once with time blocks.

| Run | Picked program on holdout | Best program in run |
|---|---|---|
| `cv=5` | 0.130 | 0.129 |
| Time blocks | 0.144 | 0.125 |

The time-block run produced the best program but did not pick it.
One run each is too little to say time-based CV hurts.
On this data, swapping the CV alone does not help.

### E6: baselines and the cost of SemPipes' design

All numbers are holdout RMSPE with the larger model.
"Sales history" adds lagged sales at least 42 days old and historical store means.
The operator cannot build these.

| Features | Alone | + sales history | + sales history, operator sees history |
|---|---|---|---|
| None | 0.150 | 0.134 | 0.134 |
| Hand-written | 0.143 | 0.121 | 0.124 |
| SemPipes optimiser, `cv=5` | 0.127 | 0.113 | **0.108** |

* The LLM's features beat our hand-written ones.
* Sales history gains 0.01 to 0.03 for every feature set.
* Letting the operator see the training history at prediction time gains another 0.005.

## Ranked breaking points

1. **Validation and error handling.**
   Broken code passes, one crash kills a run, and empty fallbacks stay silent.
   This is cheap to fix and causes the largest failures.
2. **Stateless operator.**
   `transform` sees only the rows it gets, so history features reset at prediction time.
3. **No access to the target.**
   No lags or store means, which leaves 0.01 to 0.03 RMSPE on the table.
4. **Prompt and sampling.**
   Without a time-series hint and a view of consecutive days, the LLM writes no temporal features.
5. **CV scheme.**
   Not measurably a problem yet.
   It will likely matter once target features exist, because that is where random CV leaks.

## Suggested directions for the group

These are options to discuss, ordered from cheapest to most ambitious.

**A. Harden code generation.**
Add the 3 extra checks from E2.
Validate on windows from several series instead of `head(100)`.
Catch crashes per trial in `optimise_colopro` instead of aborting the run.
Report empty fallbacks to the user.
E2 already measures the effect, and every later direction depends on it.

**B. Time-series metadata.**
Let the user declare the series ID, time column, horizon and known-in-advance columns,
for example `as_time_series(df, id="Store", time="Date", horizon=42)`.
Prompts, sampling and splits can then use that information instead of guessing.
Sampling would show a few series over consecutive days.

**C. Stateful operator.**
`fit` keeps the last N days of each series.
`transform` prepends them, computes features and drops them again.
E6 already measures what this is worth.

**D. A target-aware time-series operator.**
For example `sem_gen_ts_features(y=..., horizon=42)`.
It may build lags and rolling statistics of the target, with every lag of at least the horizon.
This is the largest measured gain, and it is where temporal CV becomes necessary.
Pair it with C, because target features also need history at prediction time.

**E. Constrained feature primitives.**
Instead of free-form pandas, the LLM combines tested building blocks
such as `lag`, `rolling_mean`, `days_since_event` and `days_until_event`.
These handle sorting, grouping and index alignment, so the reordering and crash failures disappear.
This changes how the LLM works with code, which would make it a research contribution of its own.

**F. Better evaluation.**
Use several forecast origins instead of one 6-week holdout to reduce noise.
Repeat E4 once D exists.
Add a second dataset to check that the findings generalise.
Note that `experiments/walmart/` holds the M5 data with 30k series, not Walmart Recruiting,
and M5 is too big at this stage.
Walmart Recruiting has weekly data with about 421k rows and is the better second dataset.
A second LLM, for example Gemini, would show whether the E1 patterns are specific to Qwen.

A possible split for a group: one person on A plus F, one on B plus C, one or two on D.
E fits as an alternative to D, or as a follow-up.

## Questions for the team

* Do we aim for a PR to SemPipes, or for an evaluation study that compares designs?
* Is direction D in scope, given that it changes the contract of SemPipes operators?
* Which second dataset do we add, and when?

## Caveats

One model, one optimiser run per CV scheme, 100 stores and a single 6-week holdout.
Differences below 0.01 RMSPE are within noise.
The hand-written baseline beats "no features" only with the larger model,
which shows how much small differences depend on the setup.
In the E4 and E5 runs we validated generated code on the full data as well.
Without that change, one crashing program would have ended each run.

## Reproduce

```bash
cd experiments/rossmann_store_sales/ts_eval
./run_all.sh
```

`FROM="<module> <step>" ./run_all.sh` resumes from a step, for example
`FROM="e5_time_split_optimiser optimise"`.
E1 has its own script, `e1_prompt_view.py`.
Every experiment writes its CSVs and a `run.log` to `results/e*/`.
The full run takes about 3 hours, mostly LLM calls and model fits.

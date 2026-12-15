# operator: sem_gen_features, name: lag_features_naive, how_many: 13
# model: openai/qwen3.5-397b-a17b, parameters: {'temperature': 0.0}
# generated: 2026-12-15 20:29
#
# nl_prompt:
#   Create lag and rolling window features from the past values of the time series. The task is to predict the hourly count.
#
# full prompt sent to the LLM (user message):
#   
#   The dataframe `df` is loaded and in memory. Columns are also named attributes.
#   Description of the dataset in `df` (column dtypes might be inaccurate):
#   "None"
#   
#   Columns in `df` (true feature dtypes listed here, categoricals encoded as int):
#   count (int64): NaN-freq [0%], Samples [16, 40, 32, 13, 1, 1, 2, 3, 8, 14]
#   year (int32): NaN-freq [0%], Samples [2011, 2011, 2011, 2011, 2011, 2011, 2011, 2011, 2011, 2011]
#   
#   
#   This code was written by an expert datascientist working to improve predictions. Number of samples (rows) in training dataset: 17379
#   
#   This code generates additional columns that are useful for a downstream classification algorithm (such as XGBoost) predicting a target label.
#   Additional columns add new semantic information, that is they use real world knowledge on the dataset. They can e.g.
#   be feature combinations, transformations, aggregations where the new column is a function of the existing columns.
#   The scale of columns and offset does not matter. Make sure all used columns exist. Follow the above description of
#   columns closely and consider the datatypes and meanings of classes.
#   The classifier will be trained on the dataset with the generated columns and evaluated on a holdout set. The
#   evaluation metric is accuracy. The best performing code will be selected.
#   
#   The data scientist wants you to take special care of the following: Create lag and rolling window features from the past values of the time series. The task is to predict the hourly count..
#   
#   
#   
#   Make sure that the code produces exactly the same columns when applied to a new dataframe with the same input columns.
#   
#   Generate a Python function called `_sem_gen_features` that takes a single argument `df` (a pandas DataFrame) and
#   returns the modified DataFrame with up to 13 new feature columns added. Generate as many features as useful
#   for the downstream classifier, but as few as necessary to reach good performance.
#   
#   DO NOT INCLUDE EXAMPLE USAGE CODE. WRAP YOUR RESPONSE CODE IN ```python and ```.
#   
#   MAKE SURE THAT THE NEW COLUMNS HAVE MEANINGFUL NAMES.
#   
#   EXPLAIN YOUR RATIONALE FOR CHOOSING FEATURES IN COMMENTS IN THE PYTHON CODE. For each newly generated
#   feature, add a comment to the code that describes the feature, explains why you chose it and why this feature adds
#   useful real world knowledge for the downstream model. Include input samples in the comment, e.g.:
#   # (Feature name and description)
#   # Input samples: (Three samples of the columns used in the following code, e.g. 'count':
#   # [np.int64(16), np.int64(40), np.int64(32)], 'year': [np.int32(2011), np.int32(2011), np.int32(2011)], ...)

def _sem_gen_features(df):
    """
    Generate time series features for hourly count prediction.
    Creates lag and rolling window features to capture temporal patterns.
    """
    import pandas as pd
    import numpy as np
    
    # Make a copy to avoid modifying original
    df = df.copy()
    
    # (count_lag_1 - Previous hour's count)
    # Captures immediate temporal dependency - hourly counts often correlate with previous hour
    # Input samples: 'count': [np.int64(16), np.int64(40), np.int64(32)]
    df['count_lag_1'] = df['count'].shift(1).fillna(df['count'].median())
    
    # (count_lag_2 - Count from 2 hours ago)
    # Short-term pattern recognition - helps capture trends over recent hours
    # Input samples: 'count': [np.int64(16), np.int64(40), np.int64(32)]
    df['count_lag_2'] = df['count'].shift(2).fillna(df['count'].median())
    
    # (count_lag_24 - Count from 24 hours ago)
    # Daily seasonality - hourly patterns often repeat day-to-day (same hour yesterday)
    # Input samples: 'count': [np.int64(16), np.int64(40), np.int64(32)]
    df['count_lag_24'] = df['count'].shift(24).fillna(df['count'].median())
    
    # (count_lag_168 - Count from 168 hours ago / 1 week)
    # Weekly seasonality - same hour same day of week pattern
    # Input samples: 'count': [np.int64(16), np.int64(40), np.int64(32)]
    df['count_lag_168'] = df['count'].shift(168).fillna(df['count'].median())
    
    # (count_rolling_mean_6 - Rolling mean over 6 hours)
    # Short-term trend indicator - smooths out hourly noise
    # Input samples: 'count': [np.int64(16), np.int64(40), np.int64(32)]
    df['count_rolling_mean_6'] = df['count'].rolling(window=6, min_periods=1).mean()
    
    # (count_rolling_mean_24 - Rolling mean over 24 hours)
    # Daily average trend - captures daily baseline level
    # Input samples: 'count': [np.int64(16), np.int64(40), np.int64(32)]
    df['count_rolling_mean_24'] = df['count'].rolling(window=24, min_periods=1).mean()
    
    # (count_rolling_std_6 - Rolling std over 6 hours)
    # Short-term volatility - indicates stability/variability in recent hours
    # Input samples: 'count': [np.int64(16), np.int64(40), np.int64(32)]
    df['count_rolling_std_6'] = df['count'].rolling(window=6, min_periods=1).std().fillna(0)
    
    # (count_rolling_std_24 - Rolling std over 24 hours)
    # Daily volatility - indicates how much counts vary within a day
    # Input samples: 'count': [np.int64(16), np.int64(40), np.int64(32)]
    df['count_rolling_std_24'] = df['count'].rolling(window=24, min_periods=1).std().fillna(0)
    
    # (count_rolling_max_6 - Rolling max over 6 hours)
    # Recent peak indicator - helps identify if current count is near recent maximum
    # Input samples: 'count': [np.int64(16), np.int64(40), np.int64(32)]
    df['count_rolling_max_6'] = df['count'].rolling(window=6, min_periods=1).max()
    
    # (count_rolling_min_6 - Rolling min over 6 hours)
    # Recent minimum indicator - helps identify if current count is near recent minimum
    # Input samples: 'count': [np.int64(16), np.int64(40), np.int64(32)]
    df['count_rolling_min_6'] = df['count'].rolling(window=6, min_periods=1).min()
    
    # (count_diff_1 - Difference from previous hour)
    # Hour-over-hour change - captures momentum/increasing or decreasing trend
    # Input samples: 'count': [np.int64(16), np.int64(40), np.int64(32)]
    df['count_diff_1'] = df['count'].diff(1).fillna(0)
    
    # (count_diff_24 - Difference from 24 hours ago)
    # Day-over-day change at same hour - captures daily growth/decline pattern
    # Input samples: 'count': [np.int64(16), np.int64(40), np.int64(32)]
    df['count_diff_24'] = df['count'].diff(24).fillna(0)
    
    # (count_rolling_mean_12 - Rolling mean over 12 hours)
    # Half-day trend - intermediate term pattern between 6h and 24h windows
    # Input samples: 'count': [np.int64(16), np.int64(40), np.int64(32)]
    df['count_rolling_mean_12'] = df['count'].rolling(window=12, min_periods=1).mean()
    
    return df

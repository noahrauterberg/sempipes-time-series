# operator: sem_gen_features, name: lag_features_shifted, how_many: 13
# model: openai/qwen3.5-397b-a17b, parameters: {'temperature': 0.0}
# generated: 2026-12-15 21:09
#
# nl_prompt:
#   
#       Create lag and rolling window features from the past values of the time series.
#       The task is to predict the hourly count.
#
# full prompt sent to the LLM (user message):
#   
#   The dataframe `df` is loaded and in memory. Columns are also named attributes.
#   Description of the dataset in `df` (column dtypes might be inaccurate):
#   "None"
#   
#   Columns in `df` (true feature dtypes listed here, categoricals encoded as int):
#   season (category): NaN-freq [0%], Samples ['1', '1', '1', '1', '1', '1', '1', '1', '1', '1']
#   year (category): NaN-freq [0%], Samples ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
#   month (uint8): NaN-freq [0%], Samples [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
#   hour (uint8): NaN-freq [0%], Samples [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
#   holiday (category): NaN-freq [0%], Samples ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
#   workingday (category): NaN-freq [0%], Samples ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
#   count_last_hour (float64): NaN-freq [0.0058%], Samples [nan, 16.0, 40.0, 32.0, 13.0, 1.0, 1.0, 2.0, 3.0, 8.0]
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
#   The data scientist wants you to take special care of the following: 
#       Create lag and rolling window features from the past values of the time series.
#       The task is to predict the hourly count.
#   .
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
#   # Input samples: (Three samples of the columns used in the following code, e.g. 'season':
#   # ['1', '1', '1'], 'year': ['0', '0', '0'], ...)

def _sem_gen_features(df):
    """
    Generate additional features for bike sharing demand prediction.
    Creates lag and rolling window features from time series data.
    """
    import pandas as pd
    import numpy as np
    
    # Make a copy to avoid modifying original
    df = df.copy()
    
    # Ensure count_last_hour is numeric and fill NaN with 0 for calculations
    count_col = 'count_last_hour'
    df[count_col] = pd.to_numeric(df[count_col], errors='coerce').fillna(0)
    
    # (Lag feature: count from 2 hours ago)
    # Captures short-term demand patterns, useful for trending behavior
    # Input samples: count_last_hour: [nan, 16.0, 40.0]
    df['count_2_hours_ago'] = df[count_col].shift(2).fillna(0)
    
    # (Lag feature: count from 24 hours ago - same hour yesterday)
    # Captures daily seasonality, people have similar routines day-to-day
    # Input samples: count_last_hour: [nan, 16.0, 40.0], hour: [0, 1, 2]
    df['count_24_hours_ago'] = df[count_col].shift(24).fillna(0)
    
    # (Lag feature: count from 168 hours ago - same hour last week)
    # Captures weekly seasonality, weekday patterns repeat weekly
    # Input samples: count_last_hour: [nan, 16.0, 40.0], hour: [0, 1, 2]
    df['count_7_days_ago'] = df[count_col].shift(168).fillna(0)
    
    # (Rolling mean over past 6 hours)
    # Smooths short-term fluctuations, shows recent demand trend
    # Input samples: count_last_hour: [16.0, 40.0, 32.0, 13.0, 1.0, 1.0]
    df['rolling_mean_6h'] = df[count_col].rolling(window=6, min_periods=1).mean().shift(1).fillna(0)
    
    # (Rolling mean over past 24 hours)
    # Captures daily average demand level, normalizes for daily patterns
    # Input samples: count_last_hour: [16.0, 40.0, 32.0, 13.0, 1.0, 1.0, 2.0, 3.0, 8.0, 16.0]
    df['rolling_mean_24h'] = df[count_col].rolling(window=24, min_periods=1).mean().shift(1).fillna(0)
    
    # (Rolling standard deviation over past 6 hours)
    # Measures demand volatility, high variance indicates unpredictable periods
    # Input samples: count_last_hour: [16.0, 40.0, 32.0, 13.0, 1.0, 1.0]
    df['rolling_std_6h'] = df[count_col].rolling(window=6, min_periods=1).std().shift(1).fillna(0)
    
    # (Rolling max over past 12 hours)
    # Captures peak demand in recent period, useful for capacity planning
    # Input samples: count_last_hour: [16.0, 40.0, 32.0, 13.0, 1.0, 1.0, 2.0, 3.0, 8.0, 16.0, 20.0, 25.0]
    df['rolling_max_12h'] = df[count_col].rolling(window=12, min_periods=1).max().shift(1).fillna(0)
    
    # (Cyclical encoding of hour - sine component)
    # Captures circular nature of hours (23 is close to 0), preserves temporal continuity
    # Input samples: hour: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    
    # (Cyclical encoding of hour - cosine component)
    # Paired with hour_sin to fully represent cyclical hour information
    # Input samples: hour: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    
    # (Rush hour indicator - morning 7-9 and evening 17-19)
    # Bike sharing has peak demand during commute hours, critical for prediction
    # Input samples: hour: [7, 8, 9, 17, 18, 19, 12, 13, 14, 15]
    df['is_rush_hour'] = ((df['hour'] >= 7) & (df['hour'] <= 9) | (df['hour'] >= 17) & (df['hour'] <= 19)).astype(int)
    
    # (Weekend indicator derived from workingday)
    # Weekend patterns differ significantly from weekday patterns for bike usage
    # Input samples: workingday: ['0', '0', '0', '1', '1', '1', '0', '0', '1', '1']
    df['is_weekend'] = (df['workingday'] == '0').astype(int)
    
    # (Holiday indicator - already in data but ensure numeric)
    # Holidays have distinct demand patterns, typically lower commuting demand
    # Input samples: holiday: ['0', '0', '0', '0', '0', '0', '0', '0', '0', '0']
    df['is_holiday'] = (df['holiday'] == '1').astype(int)
    
    # (Season and hour interaction - peak season rush hour)
    # Combines seasonal demand patterns with time-of-day effects
    # Input samples: season: ['1', '1', '1', '2', '2', '2'], hour: [7, 8, 9, 7, 8, 9]
    df['season_rush_interaction'] = df['season'].astype(int) * df['is_rush_hour']
    
    # (Demand trend - difference between last hour and 24 hours ago)
    # Indicates if demand is increasing or decreasing compared to yesterday
    # Input samples: count_last_hour: [40.0, 32.0, 13.0], count_24_hours_ago: [35.0, 30.0, 15.0]
    df['demand_trend_24h'] = df[count_col] - df['count_24_hours_ago']
    
    return df

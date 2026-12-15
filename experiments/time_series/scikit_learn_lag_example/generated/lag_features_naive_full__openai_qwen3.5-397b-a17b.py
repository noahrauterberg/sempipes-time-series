# operator: sem_gen_features, name: lag_features_naive_full, how_many: 13
# model: openai/qwen3.5-397b-a17b, parameters: {'temperature': 0.0}
# generated: 2026-12-15 20:46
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
#   weather (category): NaN-freq [0%], Samples ['0', '0', '0', '0', '0', '2', '0', '0', '0', '0']
#   temp (float64): NaN-freq [0%], Samples [9.84, 9.02, 9.02, 9.84, 9.84, 9.84, 9.02, 8.2, 9.84, 13.12]
#   feel_temp (float64): NaN-freq [0%], Samples [14.39, 13.63, 13.63, 14.39, 14.39, 12.88, 13.63, 12.88, 14.39, 17.42]
#   humidity (float64): NaN-freq [0%], Samples [0.81, 0.8, 0.8, 0.75, 0.75, 0.75, 0.8, 0.86, 0.75, 0.76]
#   windspeed (float64): NaN-freq [0%], Samples [0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0]
#   count (int64): NaN-freq [0%], Samples [16, 40, 32, 13, 1, 1, 2, 3, 8, 14]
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
    Generate time series features for bike sharing demand prediction.
    Creates lag and rolling window features from historical count values.
    """
    import pandas as pd
    import numpy as np
    
    # Make a copy to avoid modifying original
    df = df.copy()
    
    # =========================================================================
    # LAG FEATURES - Capture autocorrelation in hourly bike rental patterns
    # =========================================================================
    
    # (count_lag_1: Bike count from 1 hour ago)
    # Captures immediate temporal dependency - recent demand strongly predicts next hour
    # Input samples: 'count': [16, 40, 32], lag_1: [NaN, 16, 40]
    df['count_lag_1'] = df['count'].shift(1)
    
    # (count_lag_24: Bike count from 24 hours ago - same hour previous day)
    # Daily seasonality - same hour on previous day is highly predictive
    # Input samples: 'count': [16, 40, 32], 'hour': [0, 1, 2], lag_24: [NaN...NaN, 16, 40]
    df['count_lag_24'] = df['count'].shift(24)
    
    # (count_lag_168: Bike count from 168 hours ago - same hour previous week)
    # Weekly seasonality - same hour same day of week captures weekly patterns
    # Input samples: 'count': [16, 40, 32], 'hour': [0, 1, 2], lag_168: [NaN...NaN, 16, 40]
    df['count_lag_168'] = df['count'].shift(168)
    
    # =========================================================================
    # ROLLING WINDOW FEATURES - Capture recent trends and volatility
    # =========================================================================
    
    # (count_rolling_mean_6: Mean count over last 6 hours)
    # Short-term trend indicator - smooths out hourly noise
    # Input samples: 'count': [16, 40, 32, 13, 1, 1], rolling_mean_6: [NaN...NaN, 17.17]
    df['count_rolling_mean_6'] = df['count'].rolling(window=6).mean()
    
    # (count_rolling_mean_24: Mean count over last 24 hours)
    # Daily trend indicator - captures full day pattern average
    # Input samples: 'count': [16, 40, 32...], rolling_mean_24: [NaN...NaN, ~20.5]
    df['count_rolling_mean_24'] = df['count'].rolling(window=24).mean()
    
    # (count_rolling_std_6: Standard deviation over last 6 hours)
    # Short-term volatility - high variance indicates unstable demand patterns
    # Input samples: 'count': [16, 40, 32, 13, 1, 1], rolling_std_6: [NaN...NaN, 15.2]
    df['count_rolling_std_6'] = df['count'].rolling(window=6).std()
    
    # (count_rolling_std_24: Standard deviation over last 24 hours)
    # Daily volatility - captures how much demand varies within a day
    # Input samples: 'count': [16, 40, 32...], rolling_std_24: [NaN...NaN, ~12.8]
    df['count_rolling_std_24'] = df['count'].rolling(window=24).std()
    
    # =========================================================================
    # TIME-BASED AGGREGATION FEATURES - Capture recurring patterns
    # =========================================================================
    
    # (hour_mean: Average count for this specific hour across all data)
    # Captures hourly seasonality - rush hours vs night hours have different baselines
    # Input samples: 'hour': [0, 1, 2], 'count': [16, 40, 32], hour_mean: [~50, ~45, ~40]
    df['hour_mean'] = df.groupby('hour')['count'].transform('mean')
    
    # (workingday_hour_mean: Average count for this hour on working days)
    # Working day patterns differ from weekends - commute hours show peaks
    # Input samples: 'workingday': ['0', '0', '1'], 'hour': [0, 1, 2], workingday_hour_mean: [~30, ~25, ~60]
    df['workingday_hour_mean'] = df.groupby(['workingday', 'hour'])['count'].transform('mean')
    
    # (holiday_hour_mean: Average count for this hour on holidays)
    # Holiday patterns differ - leisure usage vs commute usage
    # Input samples: 'holiday': ['0', '0', '1'], 'hour': [0, 1, 2], holiday_hour_mean: [~40, ~35, ~45]
    df['holiday_hour_mean'] = df.groupby(['holiday', 'hour'])['count'].transform('mean')
    
    # =========================================================================
    # WEATHER INTERACTION FEATURES - Capture environmental effects
    # =========================================================================
    
    # (temp_humidity_interaction: Temperature multiplied by humidity)
    # Comfort index - high temp + high humidity reduces bike usage (uncomfortable)
    # Input samples: 'temp': [9.84, 9.02, 9.02], 'humidity': [0.81, 0.8, 0.8], interaction: [7.97, 7.22, 7.22]
    df['temp_humidity_interaction'] = df['temp'] * df['humidity']
    
    # (windspeed_binned: Categorical windspeed - 0=calm, 1=moderate, 2=high)
    # High windspeed discourages biking - non-linear relationship
    # Input samples: 'windspeed': [0.0, 0.0, 6.0], windspeed_binned: [0, 0, 1]
    df['windspeed_binned'] = pd.cut(df['windspeed'], bins=[-0.1, 0.5, 10, 100], labels=[0, 1, 2]).astype(int)
    
    return df

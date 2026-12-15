# operator: sem_gen_features, name: lag_features_naive_time, how_many: 13
# model: openai/qwen3.5-397b-a17b, parameters: {'temperature': 0.0}
# generated: 2026-12-15 20:58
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

import numpy as np
import pandas as pd

def _sem_gen_features(df):
    # Make a copy to avoid modifying the original dataframe
    df = df.copy()
    
    # Lag features - capture temporal dependencies in bike rental patterns
    # Bike demand is highly autocorrelated; recent counts predict near-future counts
    # Input samples: 'count': [16, 40, 32, 13, 1]
    df['count_lag_1'] = df['count'].shift(1)  # Count from 1 hour ago - captures immediate temporal dependency
    
    # Input samples: 'count': [16, 40, 32, 13, 1]
    df['count_lag_24'] = df['count'].shift(24)  # Count from 24 hours ago - same hour yesterday pattern
    
    # Input samples: 'count': [16, 40, 32, 13, 1]
    df['count_lag_168'] = df['count'].shift(168)  # Count from 168 hours ago - same hour last week pattern
    
    # Rolling window features - capture recent trends and volatility in demand
    # Input samples: 'count': [16, 40, 32, 13, 1, 1, 2, 3, 8, 14]
    df['count_rolling_mean_24'] = df['count'].rolling(window=24).mean()  # Average count over past 24 hours - smooths daily pattern
    
    # Input samples: 'count': [16, 40, 32, 13, 1, 1, 2, 3, 8, 14]
    df['count_rolling_std_24'] = df['count'].rolling(window=24).std()  # Volatility over past 24 hours - captures demand variability
    
    # Input samples: 'count': [16, 40, 32, 13, 1, 1, 2, 3, 8, 14]
    df['count_rolling_mean_168'] = df['count'].rolling(window=168).mean()  # Average count over past week - weekly trend baseline
    
    # Cyclical time features - encode hour as continuous circular variable
    # Hour 0 and 23 are close in time; sin/cos preserves this relationship
    # Input samples: 'hour': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)  # Sinusoidal encoding of hour - captures daily cycle
    
    # Input samples: 'hour': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)  # Cosinusoidal encoding of hour - complements sin for full cycle
    
    # Interaction features - combine time with categorical variables for context-aware patterns
    # Working days have different hourly patterns than weekends
    # Input samples: 'workingday': ['0', '0', '0', '0', '0'], 'hour': [0, 1, 2, 3, 4]
    df['workingday_hour'] = df['workingday'].astype(int) * df['hour']  # Interaction - working day hour effect
    
    # Holidays have distinct usage patterns compared to regular days
    # Input samples: 'holiday': ['0', '0', '0', '0', '0'], 'hour': [0, 1, 2, 3, 4]
    df['holiday_hour'] = df['holiday'].astype(int) * df['hour']  # Interaction - holiday hour effect
    
    # Season affects bike usage; interaction with hour captures seasonal time-of-day patterns
    # Input samples: 'season': ['1', '1', '1', '1', '1'], 'hour': [0, 1, 2, 3, 4]
    df['season_hour'] = df['season'].astype(int) * df['hour']  # Interaction - seasonal hour pattern
    
    # Month as numeric for capturing monthly trends and seasonality
    # Input samples: 'month': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    df['month_numeric'] = df['month'].astype(int)  # Month as numeric - captures monthly seasonality
    
    # Ratio feature - current vs recent average to detect anomalies or trends
    # Input samples: 'count': [16, 40, 32, 13, 1], 'count_rolling_mean_24': [...]
    df['count_ratio_24'] = df['count'] / df['count_rolling_mean_24']  # Current count relative to 24h average
    
    return df

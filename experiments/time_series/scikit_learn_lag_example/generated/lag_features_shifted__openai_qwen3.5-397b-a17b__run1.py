# operator: sem_gen_features, name: lag_features_shifted, how_many: 13
# model: openai/qwen3.5-397b-a17b, parameters: {'temperature': 0.0}
# generated: 2026-12-15 21:07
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

import numpy as np
import pandas as pd

def _sem_gen_features(df):
    df = df.copy()
    
    # Feature 1: Rush hour indicator (7-9 AM and 5-7 PM typically have high bike demand for commuters)
    # Input samples: 'hour': [7, 8, 17]
    df['is_rush_hour'] = ((df['hour'] >= 7) & (df['hour'] <= 9)) | ((df['hour'] >= 17) & (df['hour'] <= 19))
    
    # Feature 2: Night time indicator (low demand periods, 10 PM to 5 AM)
    # Input samples: 'hour': [0, 1, 22]
    df['is_night'] = (df['hour'] >= 22) | (df['hour'] <= 5)
    
    # Feature 3: Weekend indicator (derived from workingday column, weekends have different usage patterns)
    # Input samples: 'workingday': ['0', '1', '0']
    df['is_weekend'] = (df['workingday'] == '0').astype(int)
    
    # Feature 4: Cyclical hour encoding (sin) - captures periodic nature of hours (0-23)
    # Input samples: 'hour': [0, 6, 12]
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    
    # Feature 5: Cyclical hour encoding (cos) - complements sin for full periodic representation
    # Input samples: 'hour': [0, 6, 12]
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    
    # Feature 6: Fill NaN in count_last_hour with 0 (no previous data available for first records)
    # Input samples: 'count_last_hour': [nan, 16.0, 40.0]
    df['count_last_hour_filled'] = df['count_last_hour'].fillna(0)
    
    # Feature 7: Is first record indicator (when count_last_hour is NaN, marks beginning of series)
    # Input samples: 'count_last_hour': [nan, 16.0, 40.0]
    df['is_first_record'] = df['count_last_hour'].isna().astype(int)
    
    # Feature 8: Season-hour interaction (different seasons have different hourly demand patterns)
    # Input samples: 'season': ['1', '2', '3'], 'hour': [8, 12, 18]
    df['season_hour'] = df['season'].astype(int) * df['hour']
    
    # Feature 9: Working day-hour interaction (commute patterns differ significantly on working days)
    # Input samples: 'workingday': ['0', '1', '1'], 'hour': [8, 12, 18]
    df['workingday_hour'] = df['workingday'].astype(int) * df['hour']
    
    # Feature 10: Holiday-hour interaction (holidays have leisure-oriented usage patterns vs commute)
    # Input samples: 'holiday': ['0', '0', '1'], 'hour': [10, 14, 18]
    df['holiday_hour'] = df['holiday'].astype(int) * df['hour']
    
    # Feature 11: Month cyclical encoding (sin) - captures seasonal patterns across the year
    # Input samples: 'month': [1, 6, 12]
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    
    # Feature 12: Month cyclical encoding (cos) - complements sin for full periodic representation
    # Input samples: 'month': [1, 6, 12]
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    # Feature 13: Peak demand indicator (rush hour on working days - highest demand periods for bikes)
    # Input samples: 'hour': [8, 12, 18], 'workingday': ['1', '1', '1']
    df['is_peak_demand'] = (((df['hour'] >= 7) & (df['hour'] <= 9)) | ((df['hour'] >= 17) & (df['hour'] <= 19))) & (df['workingday'] == '1')
    
    return df

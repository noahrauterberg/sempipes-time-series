# operator: sem_gen_features, name: calendar_features, how_many: 10
# model: openai/qwen3.5-397b-a17b, parameters: {'temperature': 0.0}
# generated: 2026-12-15 19:27
#
# nl_prompt:
#   Extract calendar features from the hourly timestamp column `datetime` (bike rentals in Washington D.C., 2011-2012), such as hour of day, day of week, month, year, season, public holiday and working day.
#
# full prompt sent to the LLM (user message):
#   
#   The dataframe `df` is loaded and in memory. Columns are also named attributes.
#   Description of the dataset in `df` (column dtypes might be inaccurate):
#   "None"
#   
#   Columns in `df` (true feature dtypes listed here, categoricals encoded as int):
#   datetime (datetime64[ns]): NaN-freq [0%], Samples [Timestamp('2011-01-01 00:00:00'), Timestamp('2011-01-01 01:00:00'), Timestamp('2011-01-01 02:00:00'), Timestamp('2011-01-01 03:00:00'), Timestamp('2011-01-01 04:00:00'), Timestamp('2011-01-01 05:00:00'), Timestamp('2011-01-01 06:00:00'), Timestamp('2011-01-01 07:00:00'), Timestamp('2011-01-01 08:00:00'), Timestamp('2011-01-01 09:00:00')]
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
#   The data scientist wants you to take special care of the following: Extract calendar features from the hourly timestamp column `datetime` (bike rentals in Washington D.C., 2011-2012), such as hour of day, day of week, month, year, season, public holiday and working day..
#   
#   
#   
#   Make sure that the code produces exactly the same columns when applied to a new dataframe with the same input columns.
#   
#   Generate a Python function called `_sem_gen_features` that takes a single argument `df` (a pandas DataFrame) and
#   returns the modified DataFrame with up to 10 new feature columns added. Generate as many features as useful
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
#   # Input samples: (Three samples of the columns used in the following code, e.g. 'datetime':
#   # [np.datetime64('2011-01-01T00:00:00.000000000'), np.datetime64('2011-01-01T01:00:00.000000000'), np.datetime64('2011-01-01T02:00:00.000000000')], 'year': [np.int32(2011), np.int32(2011), np.int32(2011)], ...)

def _sem_gen_features(df):
    """
    Generate semantic features from datetime for bike rental prediction.
    Extracts calendar and temporal features that capture real-world patterns
    in bike usage (rush hours, weekends, seasons, etc.)
    """
    import pandas as pd
    import numpy as np
    
    # Make a copy to avoid modifying original dataframe
    df = df.copy()
    
    # Ensure datetime column is properly typed
    df['datetime'] = pd.to_datetime(df['datetime'])
    
    # (hour) - Hour of day (0-23)
    # Bike rentals have strong hourly patterns: rush hours (7-9am, 5-7pm) show high demand,
    # while night hours show low demand. Critical for capturing daily usage cycles.
    # Input samples: 'datetime': [Timestamp('2011-01-01 00:00:00'), Timestamp('2011-01-01 01:00:00'), Timestamp('2011-01-01 02:00:00')]
    df['hour'] = df['datetime'].dt.hour
    
    # (dayofweek) - Day of week (0=Monday, 6=Sunday)
    # Weekday vs weekend patterns differ significantly: weekdays show commute peaks,
    # weekends show leisure usage patterns throughout the day.
    # Input samples: 'datetime': [Timestamp('2011-01-01 00:00:00'), Timestamp('2011-01-02 00:00:00'), Timestamp('2011-01-03 00:00:00')]
    df['dayofweek'] = df['datetime'].dt.dayofweek
    
    # (month) - Month of year (1-12)
    # Seasonal variation in bike usage: summer months have higher demand due to
    # better weather, winter months have lower demand.
    # Input samples: 'datetime': [Timestamp('2011-01-01 00:00:00'), Timestamp('2011-06-01 00:00:00'), Timestamp('2011-12-01 00:00:00')]
    df['month'] = df['datetime'].dt.month
    
    # (season) - Season (1=Winter, 2=Spring, 3=Summer, 4=Fall)
    # Weather strongly affects bike rental demand. Summer has highest usage,
    # winter has lowest. More interpretable than raw month for the model.
    # Input samples: 'datetime': [Timestamp('2011-01-01 00:00:00'), Timestamp('2011-04-01 00:00:00'), Timestamp('2011-07-01 00:00:00')]
    df['season'] = df['datetime'].dt.month.map({
        12: 1, 1: 1, 2: 1,  # Winter
        3: 2, 4: 2, 5: 2,  # Spring
        6: 3, 7: 3, 8: 3,  # Summer
        9: 4, 10: 4, 11: 4  # Fall
    })
    
    # (is_weekend) - Binary: 1 if Saturday or Sunday, 0 otherwise
    # Weekend usage patterns differ from weekdays: no commute peaks,
    # more consistent leisure usage throughout the day.
    # Input samples: 'dayofweek': [5, 6, 0]  # Saturday, Sunday, Monday
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    
    # (is_working_day) - Binary: 1 if weekday (Mon-Fri), 0 if weekend
    # Working days show distinct rush hour patterns for commuters.
    # Complements is_weekend for clearer model interpretation.
    # Input samples: 'dayofweek': [0, 5, 6]  # Monday, Saturday, Sunday
    df['is_working_day'] = (df['dayofweek'] < 5).astype(int)
    
    # (is_rush_hour) - Binary: 1 during typical commute hours (7-9am, 5-7pm)
    # Captures peak demand periods when commuters use bikes for transportation.
    # Critical feature for predicting high-demand periods.
    # Input samples: 'hour': [8, 18, 14]  # 8am, 6pm, 2pm
    df['is_rush_hour'] = ((df['hour'] >= 7) & (df['hour'] <= 9) | 
                          (df['hour'] >= 17) & (df['hour'] <= 19)).astype(int)
    
    # (hour_sin) - Sine transformation of hour
    # Captures cyclical nature of hour (23 is close to 0). Helps model
    # understand temporal continuity without discontinuity at midnight.
    # Input samples: 'hour': [0, 12, 23]
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    
    # (hour_cos) - Cosine transformation of hour
    # Paired with hour_sin to fully encode cyclical hour information.
    # Allows model to learn smooth hourly patterns.
    # Input samples: 'hour': [0, 12, 23]
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    
    return df

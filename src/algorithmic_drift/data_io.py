import pandas as pd
import pickle
import numpy as np
from pathlib import Path

from variables import groups,group_order,groupmap,group_titles,finished_usernames

# Extract cyclical time features
def fourier_encode(df):
    df['hour'] = df['post_times'].dt.hour
    df['day_of_week'] = df['post_times'].dt.dayofweek  # 0=Monday
    df['month'] = df['post_times'].dt.month
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    return df


def load_df_bypost(DATA_DIR: Path):
    with open(DATA_DIR / "collected/df_bypost_all.pkl", 'rb') as f:
        df_bypost = pickle.load(f)

    df_bypost = df_bypost.dropna(subset=['post_times']).query('likes > 0')[df_bypost['username'].isin(finished_usernames)]


    data = fourier_encode(df_bypost)


    # Time since last post (in hours)
    data['timedelta'] = data['timedelta'].fillna(-1)  # First post

    data['log_likes'] = np.log(data['likes']+1)

    # Rolling average of likes (past 14 posts)
    data['rolling_likes'] = (
        data.groupby('username')['log_likes']
        .transform(lambda x: x.shift(1).rolling(14, min_periods=1).mean())
    )

    # get the rate of change using np.gradient
    data['deriv1'] = np.gradient(data['rolling_likes'])
    data['deriv2'] = np.gradient(data['deriv1'])

    data = data[data['date'] > pd.to_datetime('2023-01-01')]

    df_bypost = df_bypost.query('username != "them"')

    return df_bypost

def get_control_split(data, REACHBACK:int = 14):

    split_before = pd.to_datetime('2024-07-01')
    data_before = data[data['date'] < split_before]
    data_before = data_before[data_before['date'] > pd.to_datetime('2024-02-01')]

    split = pd.to_datetime('2024-08-01')
    data_after = data[data['date'] >= split]
    data_after = data_after[data_after['date'] <= pd.to_datetime('2024-11-01')]

    # for the data after, only include [reachback:] for each account
    # (pandas 3.x groupby.apply drops the grouping column; cumcount keeps it)
    data_after = data_after[data_after.groupby('username', sort=False).cumcount() >= REACHBACK]

    return data_before, data_after

# def get_split_1(data, REACHBACK:int = 14):
#     date_policy1 = pd.to_datetime('2024-02-09')
#     earliest_before = pd.to_datetime('2023-10-01')

#     before_dates = pd.date_range(start=earliest_before - pd.Timedelta(days=1), end=date_policy1 - pd.Timedelta(days=14), freq='1ME') + pd.Timedelta(days=1)
    
#     data_after = data[data['date'] >= date_policy1]
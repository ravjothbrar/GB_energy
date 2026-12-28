"""Time-based splits. Nothing outside run.py's final stage should call load_test()."""
import pandas as pd

from .config import DATASET, SPIKE_QUANTILE, TARGETS, TEST, TRAIN, TUNE


def between(df, dates):
    day = df.index.floor("D").tz_localize(None)
    return df[(day >= pd.Timestamp(dates[0])) & (day <= pd.Timestamp(dates[1]))]


def split_xy(df):
    return df.filter(regex="^x_"), df[[f"y_{t}" for t in TARGETS]].set_axis(TARGETS, axis=1)


def load_train():
    return split_xy(between(pd.read_parquet(DATASET), TRAIN))


def load_tune():
    return split_xy(between(pd.read_parquet(DATASET), TUNE))


def load_test():
    return split_xy(between(pd.read_parquet(DATASET), TEST))


def spike_threshold(train_price):
    return float(train_price.quantile(SPIKE_QUANTILE))

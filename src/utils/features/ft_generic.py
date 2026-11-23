"""
Basic feature extraction
Source: https://www.kaggle.com/code/artgor/even-more-features
"""

from itertools import product

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import convolve, hilbert
from scipy.signal.windows import hann
from sklearn.linear_model import LinearRegression

from utils.features.consts import HANN_WINDOWS, PERCENTILES, SPANS, WINDOWS
from utils.features.ft_tfresh import add_features, add_more_features


def features(x) -> dict:
    fd = {}

    # basic stats
    fd["mean"] = x.mean()
    fd["std"] = x.std()
    fd["max"] = x.max()
    fd["min"] = x.min()

    # basic stats on absolute values
    fd["mean_change_abs"] = np.mean(np.diff(x))
    fd["abs_max"] = np.abs(x).max()
    fd["abs_mean"] = np.abs(x).mean()
    fd["abs_std"] = np.abs(x).std()

    # geometric and harmonic means
    fd["hmean"] = stats.hmean(np.abs(x[np.nonzero(x)[0]]))
    fd["gmean"] = stats.gmean(np.abs(x[np.nonzero(x)[0]]))

    fd["max_to_min"] = x.max() / np.abs(x.min())
    fd["max_to_min_diff"] = x.max() - np.abs(x.min())
    fd["count_big"] = len(x[np.abs(x) > 500])
    fd["sum"] = x.sum()

    # k-statistic and moments
    for i in range(1, 5):
        fd[f"kstat_{i}"] = stats.kstat(x, i)
        fd[f"moment_{i}"] = stats.moment(x, i)

    for i in [1, 2]:
        fd[f"kstatvar_{i}"] = stats.kstatvar(x, i)

    AGGS = {"std": np.std, "min": np.min, "max": np.max, "mean": np.mean}
    for agg_type, slice_length, direction in product(
        ["std", "min", "max", "mean"], [1000, 10000, 50000], ["first", "last"]
    ):
        seg = x[:slice_length] if direction == "first" else x[-slice_length:]
        fd[f"{agg_type}_{direction}_{slice_length}"] = (
            AGGS[agg_type](seg, ddof=1) if agg_type == "std" else AGGS[agg_type](seg)
        )

    fd["mean_change_rate"] = calc_change_rate(x)
    # calc_change_rate on slices of data
    for slice_length, direction in product([1000, 10000, 50000], ["first", "last"]):
        if direction == "first":
            fd[f"mean_change_rate_{direction}_{slice_length}"] = calc_change_rate(
                x[:slice_length]
            )
        elif direction == "last":
            fd[f"mean_change_rate_{direction}_{slice_length}"] = calc_change_rate(
                x[-slice_length:]
            )

    # percentiles on original and absolute values
    for p in PERCENTILES:
        fd[f"percentile_{p}"] = np.percentile(x, p)
        fd[f"abs_percentile_{p}"] = np.percentile(np.abs(x), p)

    fd["trend"] = add_trend_feature(x)
    fd["abs_trend"] = add_trend_feature(x, abs_values=True)

    fd["mad"] = x.sub(x.mean()).abs().mean()
    fd["kurt"] = x.kurtosis()
    fd["skew"] = x.skew()
    fd["median"] = x.median()

    fd["Hilbert_mean"] = np.abs(hilbert(x)).mean()

    for hw in HANN_WINDOWS:
        fd[f"Hann_window_mean_{hw}"] = (
            convolve(x, hann(hw), mode="same") / sum(hann(hw))
        ).mean()

    fd["classic_sta_lta1_mean"] = classic_sta_lta(x, 500, 10000).mean()
    fd["classic_sta_lta2_mean"] = classic_sta_lta(x, 5000, 100000).mean()
    fd["classic_sta_lta3_mean"] = classic_sta_lta(x, 3333, 6666).mean()
    fd["classic_sta_lta4_mean"] = classic_sta_lta(x, 10000, 25000).mean()
    fd["classic_sta_lta5_mean"] = classic_sta_lta(x, 50, 1000).mean()
    fd["classic_sta_lta6_mean"] = classic_sta_lta(x, 100, 5000).mean()
    fd["classic_sta_lta7_mean"] = classic_sta_lta(x, 333, 666).mean()
    fd["classic_sta_lta8_mean"] = classic_sta_lta(x, 4000, 10000).mean()

    # exponential rolling statistics
    ewma = pd.Series.ewm
    for s in SPANS:
        fd[f"exp_Moving_average_{s}_mean"] = (ewma(x, span=s).mean()).mean(skipna=True)
        fd[f"exp_Moving_average_{s}_std"] = (ewma(x, span=s).mean()).std(skipna=True)
        fd[f"exp_Moving_std_{s}_mean"] = (ewma(x, span=s).std()).mean(skipna=True)
        fd[f"exp_Moving_std_{s}_std"] = (ewma(x, span=s).std()).std(skipna=True)

    fd["iqr"] = np.subtract(*np.percentile(x, [75, 25]))
    fd["iqr1"] = np.subtract(*np.percentile(x, [95, 5]))
    fd["ave10"] = stats.trim_mean(x, 0.1)

    # statistics on rolling windows of various sizes
    for w in WINDOWS:
        x_roll_std = x.rolling(w).std().dropna().values
        x_roll_mean = x.rolling(w).mean().dropna().values

        fd["ave_roll_std_" + str(w)] = x_roll_std.mean()
        fd["std_roll_std_" + str(w)] = x_roll_std.std()
        fd["max_roll_std_" + str(w)] = x_roll_std.max()
        fd["min_roll_std_" + str(w)] = x_roll_std.min()

        for p in PERCENTILES:
            fd[f"percentile_roll_std_{p}"] = np.percentile(x_roll_std, p)

        fd["ave_roll_mean_" + str(w)] = x_roll_mean.mean()
        fd["std_roll_mean_" + str(w)] = x_roll_mean.std()
        fd["max_roll_mean_" + str(w)] = x_roll_mean.max()
        fd["min_roll_mean_" + str(w)] = x_roll_mean.min()

        for p in PERCENTILES:
            fd[f"percentile_roll_mean_{p}"] = np.percentile(x_roll_mean, p)

    # Higher overview for explaining energy and bursts on a longer timescale
    # Remember data count = 629_145_480, batch_size = CHUNK_SIZE (10_000_000)
    for k in (10_000, 50_000):
        for name, chunk in (("first", x[:k]), ("last", x[-k:])):
            fd[f"std_{name}_{k}"] = chunk.std()
            fd[f"mean_{name}_{k}"] = chunk.mean()
            fd[f"absmax_{name}_{k}"] = np.abs(chunk).max()

    add_features(fd, x)
    add_more_features(fd, x)
    return fd


def add_trend_feature(arr, abs_values=False):
    idx = np.array(range(len(arr)))
    if abs_values:
        arr = np.abs(arr)
    lr = LinearRegression()
    lr.fit(idx.reshape(-1, 1), arr)
    return lr.coef_[0]


def classic_sta_lta(x, length_sta, length_lta):
    x = np.asarray(x, dtype=np.float64)
    sta = np.cumsum(x**2)

    # Convert to float
    sta = np.require(sta, dtype=np.float64)

    # Copy for LTA
    lta = sta.copy()

    # Compute the STA and the LTA
    sta[length_sta:] = sta[length_sta:] - sta[:-length_sta]
    sta /= length_sta
    lta[length_lta:] = lta[length_lta:] - lta[:-length_lta]
    lta /= length_lta

    # Pad zeros
    sta[: length_lta - 1] = 0

    # Avoid division by zero by setting zero values to tiny float
    dtiny = np.finfo(0.0).tiny
    idx = lta < dtiny
    lta[idx] = dtiny

    return sta / lta


def calc_change_rate(x):
    change = (np.diff(x) / x[:-1]).values
    change = change[np.nonzero(change)[0]]
    change = change[~np.isnan(change)]
    change = change[change != -np.inf]
    change = change[change != np.inf]
    return np.mean(change)

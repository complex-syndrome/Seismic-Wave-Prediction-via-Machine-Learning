"""
Name: Time Series Feature extraction based on scalable hypothesis tests
Source: https://github.com/blue-yonder/tsfresh, https://www.kaggle.com/code/artgor/even-more-features
Note: Time-consuming, very
"""

from itertools import pairwise, product

import numpy as np
from tsfresh.feature_extraction import feature_calculators as tsf

from utils.features.consts import (
    AUTOCORR_LAGS,
    BORDERS,
    COEFS,
    LAGS,
    PEAKS,
    PERCENTILES,
)


def add_more_features(fd: dict, x) -> None:
    fd["abs_energy"] = tsf.abs_energy(x)
    fd["abs_sum_of_changes"] = tsf.absolute_sum_of_changes(x)
    fd["count_above_mean"] = tsf.count_above_mean(x)
    fd["count_below_mean"] = tsf.count_below_mean(x)
    fd["mean_abs_change"] = tsf.mean_abs_change(x)
    fd["mean_change"] = tsf.mean_change(x)
    fd["var_larger_than_std_dev"] = tsf.variance_larger_than_standard_deviation(x)
    fd["ratio_unique_values"] = tsf.ratio_value_number_to_time_series_length(x)
    fd["first_loc_min"] = tsf.first_location_of_minimum(x)
    fd["first_loc_max"] = tsf.first_location_of_maximum(x)
    fd["last_loc_min"] = tsf.last_location_of_minimum(x)
    fd["last_loc_max"] = tsf.last_location_of_maximum(x)
    fd["long_strk_above_mean"] = tsf.longest_strike_above_mean(x)
    fd["long_strk_below_mean"] = tsf.longest_strike_below_mean(x)
    fd["cid_ce_0"] = tsf.cid_ce(x, False)
    fd["cid_ce_1"] = tsf.cid_ce(x, True)

    for lag in LAGS:
        fd[f"time_rev_asym_stat_{lag}"] = tsf.time_reversal_asymmetry_statistic(x, lag)

    for coeff, attr in product([1, 2, 3, 4, 5], ["real", "imag", "angle"]):
        fd[f"fft_{coeff}_{attr}"] = next(
            iter(tsf.fft_coefficient(x, [{"coeff": coeff, "attr": attr}]))
        )[1]


def add_features(fd: dict, x) -> None:
    fd["range_minf_m4000"] = tsf.range_count(x, -np.inf, -4000)
    fd["range_p4000_pinf"] = tsf.range_count(x, 4000, np.inf)

    for i, j in pairwise(BORDERS):
        fd[f"range_{i}_{j}"] = tsf.range_count(x, i, j)

    for autocorr_lag in AUTOCORR_LAGS:
        fd[f"autocorrelation_{autocorr_lag}"] = tsf.autocorrelation(x, autocorr_lag)
        fd[f"c3_{autocorr_lag}"] = tsf.c3(x, autocorr_lag)

    for p in PERCENTILES:
        fd[f"binned_entropy_{p}"] = tsf.binned_entropy(x, p)

    fd["num_crossing_0"] = tsf.number_crossing_m(x, 0)

    for peak in PEAKS:
        fd[f"num_peaks_{peak}"] = tsf.number_peaks(x, peak)

    for c in COEFS:
        fd[f"spkt_welch_density_{c}"] = next(
            iter(tsf.spkt_welch_density(x, [{"coeff": c}]))
        )[1]
        fd[f"time_rev_asym_stat_{c}"] = tsf.time_reversal_asymmetry_statistic(x, c)

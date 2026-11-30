from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import kurtosis
from sklearn.linear_model import HuberRegressor, RANSACRegressor

from utils.config import CONFIG, FP
from utils.features.ft_generic import features
from utils.features.ft_geomann import feature_gen


def select_features() -> Callable:
    match CONFIG.feature_processing:
        case FP.even_more_features:
            return even_more_features
        case FP.solution2ndplace:
            return solution2ndplace
        case FP.solution1stplace:
            return solution1stplace
        case _:
            raise NotImplementedError(
                f"Fetaure processing function for `{CONFIG.feature_processing.name}` not implemented yet."
            )


def even_more_features(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = pd.Series(x)

    zc = np.fft.fft(x)
    realFFT = pd.Series(np.real(zc))
    imagFFT = pd.Series(np.imag(zc))
    del zc

    main_dict = features(x)

    r_dict = features(realFFT)
    del realFFT

    i_dict = features(imagFFT)
    del imagFFT

    for k, v in r_dict.items():
        if k not in ["target", "seg_id"]:
            main_dict[f"fftr_{k}"] = v
    del r_dict

    for k, v in i_dict.items():
        if k not in ["target", "seg_id"]:
            main_dict[f"ffti_{k}"] = v
    del i_dict

    return main_dict


def solution2ndplace(x: np.ndarray, n_bins=15) -> dict:
    x = x - x.mean()
    f = {}
    peaks, _ = find_peaks(np.abs(x), height=50)
    mask = np.ones(len(x), bool)
    for p in peaks:
        mask[max(0, p - 50) : p + 50] = False  # window size is a guess; tune it
    f["std_nopeak"] = x[mask].std() if mask.any() else x.std()

    t = x[np.abs(x) < 20]
    f["kurtosis_truncated"] = kurtosis(t)

    for h in range(50, 201, 25):
        f[f"peak_count_{h}"] = len(find_peaks(np.abs(x), height=h)[0])

    for hi, lo in [(95, 5), (90, 10), (80, 20), (70, 30), (60, 40)]:
        f[f"percentile_{hi}"] = np.percentile(x, hi) - np.percentile(x, lo)

    spec = np.abs(np.fft.rfft(x))
    for i, b in enumerate(np.array_split(spec, n_bins)):
        f[f"power_{i}"] = b.mean()

    # trend of std over 30 sub-chunks
    stds = np.array([c.std() for c in np.array_split(x[np.abs(x) < 20], 30)])
    idx = np.arange(30).reshape(-1, 1)
    f["slope_ransac"] = RANSACRegressor().fit(idx, stds).estimator_.coef_[0]
    f["slope_error"] = abs(f["slope_ransac"] - HuberRegressor().fit(idx, stds).coef_[0])
    return f


def solution1stplace(x) -> dict:
    return dict(feature_gen(x))

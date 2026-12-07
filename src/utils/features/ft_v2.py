"""
Adopted from https://www.kaggle.com/competitions/LANL-Earthquake-Prediction/writeups/jun-koda-2nd-place-solution
"""

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import kurtosis
from sklearn.linear_model import HuberRegressor, RANSACRegressor


def v2(x: np.ndarray, n_bins=15) -> dict:
    # Most influential features from the reference, keep the feature numbers lower to provide faster execution times and possibly better predictions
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

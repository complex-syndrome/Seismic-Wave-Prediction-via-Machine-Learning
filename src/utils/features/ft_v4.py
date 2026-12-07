"""
Selected features, with formulas taken from previously defined features
Keys defined differently by v1 and v2 are split into <key>_v1 and <key>_v2.
"""

import librosa
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import kurtosis
from sklearn.linear_model import HuberRegressor, RANSACRegressor
from tsfresh.feature_extraction import feature_calculators as tsf

from utils.features.ft_v1a import calc_change_rate
from utils.features.ft_v3 import denoise_signal, denoise_signal_simple, noise


def v4(x) -> dict:
    x = np.asarray(x, dtype=np.float64)

    # ---------- v1 ----------
    s = pd.Series(x)
    abs_x = np.abs(x)

    zc = np.fft.fft(x)
    fftr = pd.Series(np.real(zc))
    ffti = pd.Series(np.imag(zc))
    del zc

    def roll_std(series, w):
        return series.rolling(w).std().dropna().values

    roll = {w: roll_std(s, w) for w in (10, 50, 100, 500, 1000, 10000)}
    fftr_roll = {w: roll_std(fftr, w) for w in (500, 1000, 10000)}

    last_w = 10000
    roll_last = roll_std(s, last_w)
    fftr_roll_last = roll_std(fftr, last_w)

    exp_std_300 = s.ewm(span=300).std()

    # ---------- v2 ----------
    xc = x - x.mean()
    abs_xc = np.abs(xc)

    peaks_50, _ = find_peaks(abs_xc, height=50)
    mask = np.ones(len(xc), bool)
    for p in peaks_50:
        mask[max(0, p - 50) : p + 50] = False

    truncated = xc[abs_xc < 20]

    spec = np.abs(np.fft.rfft(xc))
    power = [b.mean() for b in np.array_split(spec, 15)]

    stds = np.array([c.std() for c in np.array_split(truncated, 30)])
    idx = np.arange(30).reshape(-1, 1)
    slope_ransac = RANSACRegressor().fit(idx, stds).estimator_.coef_[0]
    slope_huber = HuberRegressor().fit(idx, stds).coef_[0]

    # ---------- v3 ----------
    z = x + noise
    z = z - np.median(z)
    den = denoise_signal(z)
    den_simple = denoise_signal_simple(z)

    mfcc_mean = librosa.feature.mfcc(y=z).mean(axis=1)
    mfcc_mean_den = librosa.feature.mfcc(y=den_simple).mean(axis=1)
    contrast = librosa.feature.spectral_contrast(y=z).mean(axis=1)
    contrast_den = librosa.feature.spectral_contrast(y=den_simple).mean(axis=1)

    z_roll20 = pd.Series(z).rolling(20).std().dropna().values
    den_roll50 = pd.Series(den_simple).rolling(50).std().dropna().values

    hann_z = np.hanning(len(z))
    fftrhann = np.sum(np.abs(np.fft.fft(hann_z * z)[:20000]))
    fftrhann_den = np.sum(np.abs(np.fft.fft(hann_z * den)[:20000]))

    # ---------- Features ----------
    ret = {}

    ret["percentile_5"] = np.percentile(x, 5)
    ret["percentile_10"] = np.percentile(x, 10)
    ret["percentile_20"] = np.percentile(x, 20)
    ret["percentile_25"] = np.percentile(x, 25)
    ret["percentile_30"] = np.percentile(x, 30)
    ret["percentile_60_v1"] = np.percentile(x, 60)
    ret["percentile_60_v2"] = np.percentile(xc, 60) - np.percentile(xc, 40)
    ret["percentile_70_v1"] = np.percentile(x, 70)
    ret["percentile_70_v2"] = np.percentile(xc, 70) - np.percentile(xc, 30)
    ret["percentile_75"] = np.percentile(x, 75)
    ret["percentile_80_v1"] = np.percentile(x, 80)
    ret["percentile_80_v2"] = np.percentile(xc, 80) - np.percentile(xc, 20)
    ret["percentile_90_v1"] = np.percentile(x, 90)
    ret["percentile_90_v2"] = np.percentile(xc, 90) - np.percentile(xc, 10)
    ret["percentile_95_v1"] = np.percentile(x, 95)
    ret["percentile_95_v2"] = np.percentile(xc, 95) - np.percentile(xc, 5)

    ret["abs_percentile_40"] = np.percentile(abs_x, 40)
    ret["abs_percentile_50"] = np.percentile(abs_x, 50)
    ret["abs_percentile_70"] = np.percentile(abs_x, 70)
    ret["abs_percentile_80"] = np.percentile(abs_x, 80)
    ret["abs_percentile_90"] = np.percentile(abs_x, 90)
    ret["abs_percentile_95"] = np.percentile(abs_x, 95)

    ret["percentile_roll_std_1"] = np.percentile(roll_last, 1)
    ret["percentile_roll_std_5"] = np.percentile(roll_last, 5)
    ret["percentile_roll_std_10"] = np.percentile(roll_last, 10)
    ret["percentile_roll_std_20"] = np.percentile(roll_last, 20)
    ret["percentile_roll_std_25"] = np.percentile(roll_last, 25)
    ret["percentile_roll_std_30"] = np.percentile(roll_last, 30)
    ret["percentile_roll_std_40"] = np.percentile(roll_last, 40)
    ret["percentile_roll_std_50"] = np.percentile(roll_last, 50)

    ret["iqr"] = np.subtract(*np.percentile(x, [75, 25]))
    ret["iqr1"] = np.subtract(*np.percentile(x, [95, 5]))

    ret["power_0"] = power[0]
    ret["power_1"] = power[1]
    ret["power_2"] = power[2]
    ret["power_3"] = power[3]
    ret["power_4"] = power[4]
    ret["power_5"] = power[5]
    ret["power_6"] = power[6]
    ret["power_7"] = power[7]
    ret["power_8"] = power[8]
    ret["power_9"] = power[9]
    ret["power_10"] = power[10]
    ret["power_11"] = power[11]
    ret["power_12"] = power[12]
    ret["power_13"] = power[13]
    ret["power_14"] = power[14]

    ret["peak_count_50"] = len(peaks_50)
    ret["peak_count_75"] = len(find_peaks(abs_xc, height=75)[0])
    ret["peak_count_100"] = len(find_peaks(abs_xc, height=100)[0])
    ret["peak_count_125"] = len(find_peaks(abs_xc, height=125)[0])
    ret["peak_count_150"] = len(find_peaks(abs_xc, height=150)[0])
    ret["peak_count_175"] = len(find_peaks(abs_xc, height=175)[0])
    ret["peak_count_200"] = len(find_peaks(abs_xc, height=200)[0])

    ret["LGBM_autocorr5"] = tsf.autocorrelation(pd.Series(z), 5)
    ret["LGBM_num_peaks_2_denoise_simple"] = tsf.number_peaks(den_simple, 2)
    ret["LGBM_fftrhann20000_diff_rate"] = (fftrhann - fftrhann_den) / fftrhann

    ret["ffti_fft_3_angle"] = next(
        iter(tsf.fft_coefficient(ffti, [{"coeff": 3, "attr": "angle"}]))
    )[1]
    ret["ffti_percentile_75"] = np.percentile(ffti, 75)
    ret["ffti_range_-1000_0"] = tsf.range_count(ffti, -1000, 0)

    ret["median"] = s.median()
    ret["mad"] = s.sub(s.mean()).abs().mean()

    ret["std_nopeak"] = xc[mask].std() if mask.any() else xc.std()
    ret["std_first_1000"] = np.std(s[:1000], ddof=1)

    ret["slope_error"] = abs(slope_ransac - slope_huber)
    ret["slope_ransac"] = slope_ransac

    ret["autocorrelation_10"] = tsf.autocorrelation(s, 10)

    ret["kurtosis_truncated"] = kurtosis(truncated)

    ret["num_peaks_10"] = tsf.number_peaks(s, 10)
    ret["num_crossing_0"] = tsf.number_crossing_m(s, 0)

    ret["range_-1000_0"] = tsf.range_count(s, -1000, 0)
    ret["range_0_1000"] = tsf.range_count(s, 0, 1000)

    ret["exp_Moving_std_300_mean"] = exp_std_300.mean(skipna=True)
    ret["exp_Moving_std_300_std"] = exp_std_300.std(skipna=True)

    ret["mean_change_rate"] = calc_change_rate(s)
    ret["mean_change_rate_first_1000"] = calc_change_rate(s[:1000])
    ret["mean_change_rate_first_10000"] = calc_change_rate(s[:10000])
    ret["mean_change_rate_first_50000"] = calc_change_rate(s[:50000])
    ret["mean_change_rate_last_10000"] = calc_change_rate(s[-10000:])
    ret["mean_change_rate_last_50000"] = calc_change_rate(s[-50000:])

    ret["fftr_percentile_roll_std_80"] = np.percentile(fftr_roll_last, 80)
    ret["fftr_percentile_roll_std_95"] = np.percentile(fftr_roll_last, 95)
    ret["fftr_percentile_95"] = np.percentile(fftr, 95)

    ret["fftr_std_roll_std_500"] = fftr_roll[500].std()
    ret["fftr_std_roll_std_1000"] = fftr_roll[1000].std()
    ret["fftr_std_roll_std_10000"] = fftr_roll[10000].std()

    ret["fftr_binned_entropy_20"] = tsf.binned_entropy(fftr, 20)
    ret["fftr_binned_entropy_30"] = tsf.binned_entropy(fftr, 30)

    ret["fftr_max_to_min_diff"] = fftr.max() - np.abs(fftr.min())
    ret["fftr_range_-2000_-1000"] = tsf.range_count(fftr, -2000, -1000)
    ret["fftr_absmax_first_10000"] = np.abs(fftr[:10000]).max()

    ret["ave_roll_std_10"] = roll[10].mean()
    ret["ave_roll_std_50"] = roll[50].mean()
    ret["ave_roll_std_100"] = roll[100].mean()
    ret["ave_roll_std_500"] = roll[500].mean()
    ret["ave_roll_mean_1000"] = s.rolling(1000).mean().dropna().values.mean()

    ret["std_roll_std_50"] = roll[50].std()
    ret["std_roll_std_100"] = roll[100].std()
    ret["std_roll_std_500"] = roll[500].std()
    ret["min_roll_std_50"] = roll[50].min()
    ret["min_roll_std_100"] = roll[100].min()
    ret["min_roll_std_500"] = roll[500].min()
    ret["min_roll_std_1000"] = roll[1000].min()
    ret["min_roll_std_10000"] = roll[10000].min()

    ret["NN_LGBM_percentile_roll20_std_50"] = np.percentile(z_roll20, 50)
    ret["NN_LGBM_mfcc_mean18"] = mfcc_mean[18]
    ret["NN_LGBM_mfcc_mean4"] = mfcc_mean[4]

    ret["NN_q95_roll20_std"] = np.quantile(z_roll20, 0.95)
    ret["NN_median_roll50_std_denoise_simple"] = np.median(den_roll50)

    ret["NN_num_peaks_3_denoise"] = tsf.number_peaks(den, 3)
    ret["NN_lib_zero_cross_rate_denoise_simple"] = librosa.feature.zero_crossing_rate(
        den_simple
    )[0].mean()

    ret["NN_mfcc_mean2"] = mfcc_mean[2]
    ret["NN_mfcc_mean5"] = mfcc_mean[5]

    ret["NN_mfcc_mean_denoise_simple1"] = mfcc_mean_den[1]
    ret["NN_mfcc_mean_denoise_simple2"] = mfcc_mean_den[2]
    ret["NN_mfcc_mean_denoise_simple5"] = mfcc_mean_den[5]
    ret["NN_mfcc_mean_denoise_simple10"] = mfcc_mean_den[10]

    ret["NN_quant99"] = np.quantile(z, 0.99)
    ret["NN_absquant95"] = np.quantile(np.abs(z), 0.95)
    ret["NN_abssumgreater15"] = np.sum(np.abs(z[np.abs(z) > 15]))
    ret["NN_zero_crossings_denoise"] = len(np.where(np.diff(np.sign(den)))[0])
    ret["NN_lib_spectral_contrast_denoise_simple2"] = contrast_den[2]
    ret["NN_lib_spectral_contrast0"] = contrast[0]
    ret["NN_fftr_sum"] = np.sum(np.abs(np.fft.fft(z))[:75000])
    ret["NN_fftr_max_denoise"] = np.max(np.abs(np.fft.fft(den))[:75000])

    return ret

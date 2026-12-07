"""
Adopted from https://www.kaggle.com/code/dkaraflos/1-geomean-nn-and-6featlgbm-2-259-private-lb
"""

import librosa
import numpy as np
import pandas as pd
import pywt
from tsfresh.feature_extraction import feature_calculators

# functions for feature generation
# Create random noise for robustness
noise = np.random.normal(0, 0.5, 150_000)


# Mean Absolute Deviation
def maddest(d, axis=None):
    return np.mean(np.absolute(d - np.mean(d, axis)), axis)


# Denoise the raw signal given a segment x
def denoise_signal(x, wavelet="db4", level=1):
    coeff = pywt.wavedec(x, wavelet, mode="per")
    sigma = (1 / 0.6745) * maddest(coeff[-level])
    uthresh = sigma * np.sqrt(2 * np.log(len(x)))
    coeff[1:] = (pywt.threshold(i, value=uthresh, mode="hard") for i in coeff[1:])

    return pywt.waverec(coeff, wavelet, mode="per")


# Denoise the raw signal (simplified) given a segment x
def denoise_signal_simple(x, wavelet="db4", level=1):
    coeff = pywt.wavedec(x, wavelet, mode="per")
    # univeral threshold
    uthresh = 10
    coeff[1:] = (pywt.threshold(i, value=uthresh, mode="hard") for i in coeff[1:])
    # Reconstruct the signal using the thresholded coefficients
    return pywt.waverec(coeff, wavelet, mode="per")


# Generate the features given a segment z
def feature_gen(z):
    X = pd.DataFrame(index=[0], dtype=np.float64)

    # Add noise, subtract median to remove bias from mean/median as time passes in the experiment
    # Save the result as a new segment, z
    z = z + noise
    z = z - np.median(z)

    # Save denoised versions of z
    den_sample = denoise_signal(z)
    den_sample_simple = denoise_signal_simple(z)

    # Mel-frequency cepstral coefficients
    mfcc = librosa.feature.mfcc(y=z)
    mfcc_mean = mfcc.mean(axis=1)
    mfcc_denoise_simple = librosa.feature.mfcc(y=den_sample_simple)
    mfcc_mean_denoise_simple = mfcc_denoise_simple.mean(axis=1)  # 0-19

    # Spectral contrast
    lib_spectral_contrast_denoise_simple = librosa.feature.spectral_contrast(
        y=den_sample_simple
    ).mean(
        axis=1
    )  # 0-6
    lib_spectral_contrast = librosa.feature.spectral_contrast(y=z).mean(axis=1)  # 0-6

    # Neural network features
    X["NN_zero_crossings_denoise"] = len(np.where(np.diff(np.sign(den_sample)))[0])
    X["NN_LGBM_percentile_roll20_std_50"] = np.percentile(
        pd.Series(z).rolling(20).std().dropna().values, 50
    )
    X["NN_q95_roll20_std"] = np.quantile(
        pd.Series(z).rolling(20).std().dropna().values, 0.95
    )
    X["NN_LGBM_mfcc_mean4"] = mfcc_mean[4]
    X["NN_lib_spectral_contrast0"] = lib_spectral_contrast[0]
    X["NN_num_peaks_3_denoise"] = feature_calculators.number_peaks(den_sample, 3)
    X["NN_mfcc_mean_denoise_simple2"] = mfcc_mean_denoise_simple[2]
    X["NN_mfcc_mean5"] = mfcc_mean[5]
    X["NN_mfcc_mean2"] = mfcc_mean[2]
    X["NN_mfcc_mean_denoise_simple5"] = mfcc_mean_denoise_simple[5]
    X["NN_absquant95"] = np.quantile(np.abs(z), 0.95)
    X["NN_median_roll50_std_denoise_simple"] = np.median(
        pd.Series(den_sample_simple).rolling(50).std().dropna().values
    )
    X["NN_mfcc_mean_denoise_simple1"] = mfcc_mean_denoise_simple[1]
    X["NN_quant99"] = np.quantile(z, 0.99)
    X["NN_lib_zero_cross_rate_denoise_simple"] = librosa.feature.zero_crossing_rate(
        den_sample_simple
    )[0].mean()
    X["NN_fftr_max_denoise"] = np.max(
        pd.Series(np.abs(np.fft.fft(den_sample)))[0:75000]
    )
    X["NN_abssumgreater15"] = np.sum(abs(z[np.where(abs(z) > 15)]))
    X["NN_LGBM_mfcc_mean18"] = mfcc_mean[18]
    X["NN_lib_spectral_contrast_denoise_simple2"] = (
        lib_spectral_contrast_denoise_simple[2]
    )
    X["NN_fftr_sum"] = np.sum(pd.Series(np.abs(np.fft.fft(z)))[0:75000])
    X["NN_mfcc_mean_denoise_simple10"] = mfcc_mean_denoise_simple[10]

    # Extra features only LGBM used.
    X["LGBM_num_peaks_2_denoise_simple"] = feature_calculators.number_peaks(
        den_sample_simple, 2
    )
    X["LGBM_autocorr5"] = feature_calculators.autocorrelation(pd.Series(z), 5)

    # Windowed fast fourier transformations
    fftrhann20000 = np.sum(np.abs(np.fft.fft(np.hanning(len(z)) * z)[:20000]))
    fftrhann20000_denoise = np.sum(
        np.abs(np.fft.fft(np.hanning(len(z)) * den_sample)[:20000])
    )
    fftrhann20000_diff_rate = (fftrhann20000 - fftrhann20000_denoise) / fftrhann20000

    X["LGBM_fftrhann20000_diff_rate"] = fftrhann20000_diff_rate

    return X


def v3(x) -> dict:
    return feature_gen(x).iloc[0].to_dict()

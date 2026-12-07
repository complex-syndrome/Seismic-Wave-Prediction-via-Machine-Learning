"""
Basic feature extraction
Source: https://www.kaggle.com/code/artgor/even-more-features
"""

import numpy as np
import pandas as pd

from utils.features.ft_v1a import features


def v1(x) -> dict:
    """
    Calculate all features(x) for base x (acoustic_data) and
    Fast-Fourier Transformation (FFT) for both Real and Imaginary portions of x
    FFT generated features are prefixed with fftr_ or ffti_, depending on whether computed from Real or Imaginary part of domain
    """
    x = np.asarray(x, dtype=np.float64)
    x = pd.Series(x)

    zc = np.fft.fft(x)
    realFFT = pd.Series(np.real(zc))
    imagFFT = pd.Series(np.imag(zc))
    del zc

    ret = features(x)

    r_dict = features(realFFT)
    del realFFT

    i_dict = features(imagFFT)
    del imagFFT

    for k, v in r_dict.items():
        if k not in ["target", "seg_id"]:
            ret[f"fftr_{k}"] = v
    del r_dict

    for k, v in i_dict.items():
        if k not in ["target", "seg_id"]:
            ret[f"ffti_{k}"] = v
    del i_dict

    return ret

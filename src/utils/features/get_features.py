import numpy as np
import pandas as pd

from utils.features.ft_generic import features


def all_features(x):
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

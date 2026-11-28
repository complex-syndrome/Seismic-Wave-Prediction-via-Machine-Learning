import numpy as np

from utils.config import CONFIG, PTC


# Modify ttf (target to predict, maybe will yield better results?)
def process_ttf(ttf: np.ndarray) -> np.ndarray:
    match CONFIG.process_ttf:
        case PTC.identity:
            return ttf
        case PTC.sqrt:
            return np.sqrt(ttf)
        case PTC.tfrac:
            return __time_fraction(ttf)
        case PTC.tmod:
            return __modified_ttf(ttf)
        case _:
            raise NotImplementedError


def __time_fraction(ttf: np.ndarray) -> np.ndarray:
    # https://www.kaggle.com/competitions/LANL-Earthquake-Prediction/writeups/glory-or-death-5th-place-solution
    # time_to_failure/time_between_quakes
    starts = np.flatnonzero(np.r_[True, np.diff(ttf) > 0])
    maxes = np.maximum.reduceat(ttf, starts)
    lengths = np.diff(np.r_[starts, len(ttf)])
    cycle_max = np.repeat(maxes, lengths)
    return ttf / cycle_max


def __modified_ttf(ttf: np.ndarray) -> np.ndarray:
    # https://www.kaggle.com/competitions/LANL-Earthquake-Prediction/writeups/character-ranking-3rd-place-memo
    max_ttf_list = np.array([8.828100, 8.566000, 14.751800, 9.459500])
    chunk_length_list = np.array([33988602, 32976890, 56791029, 36417529])

    n = chunk_length_list // CONFIG.window_len
    w = n + 1
    order = np.argsort(max_ttf_list)
    vals, cum = max_ttf_list[order], np.cumsum(w[order])
    return __time_fraction(ttf) * float(vals[np.searchsorted(cum, cum[-1] / 2)])

import numpy as np

from utils.config import CONFIG, PTC


# Modify ttf (target to predict, maybe will yield better results?)
def process_ttf(ttf: np.ndarray) -> np.ndarray:
    match CONFIG.process_ttf:
        case PTC.identity:
            return ttf
        case PTC.sqrt:
            return np.sqrt(
                ttf
            )  # Idea from https://www.kaggle.com/competitions/LANL-Earthquake-Prediction/writeups/kha-vo-my-no-test-leak-23rd-solution
        case PTC.tfrac:
            return __time_fraction(ttf)
        case PTC.tmod:
            return __modified_ttf(ttf)
        case _:
            raise NotImplementedError


def __time_fraction(ttf: np.ndarray) -> np.ndarray:  # tfrac
    # Idea from https://www.kaggle.com/competitions/LANL-Earthquake-Prediction/writeups/glory-or-death-5th-place-solution
    # time_to_failure `div` time_between_quakes

    # Example:
    # ttf = [3, 2, 1, 9, 6, 3, 0.5, 5, 4]
    #         cycle 1 | cycle 2     | cycle 3
    # starts = [0, 3, 7]  ### [0:2, 3:6, 7:8]
    # maxes = [3, 9, 5]
    # lengths = [3, 4, 2]  ### [0:2, 3:6, 7:8]
    # cycle_max = [ 3 3 3 9 9 9 9 5 5 ]
    # return [1. 0.66666667 0.33333333 1. 0.66666667 0.33333333 0.05555556 1. 0.8]

    starts = np.flatnonzero(np.r_[True, np.diff(ttf) > 0])  # .r_ = Array concat
    maxes = np.maximum.reduceat(ttf, starts)
    lengths = np.diff(np.r_[starts, len(ttf)])
    cycle_max = np.repeat(maxes, lengths)
    return ttf / cycle_max


def __modified_ttf(ttf: np.ndarray) -> np.ndarray:  # tmod
    # Adopted from https://www.kaggle.com/competitions/LANL-Earthquake-Prediction/writeups/character-ranking-3rd-place-memo
    # Rescales TTF

    # Example:
    # window = 150_000
    # n = [226, 219, 378, 242]
    # w = [227, 220, 379, 243]
    # order = [1, 0, 3, 2]
    # vals = [8.566 , 8.8281, 9.4595, 14.7518]
    # cum = [ 220, 447, 690, 1069]

    # ttf = [3, 2, 1, 9, 6, 3, 0.5, 5, 4]
    # tfrac(ttf) = [1. 0.66666667 0.33333333 1. 0.66666667 0.33333333 0.05555556 1. 0.8]
    # return [9.4595 6.30633333 3.15316667 9.4595 6.30633333 3.15316667 0.52552778 9.4595 7.5676]

    max_ttf_list = np.array([8.828100, 8.566000, 14.751800, 9.459500])
    chunk_length_list = np.array([33988602, 32976890, 56791029, 36417529])

    n = chunk_length_list // CONFIG.window_len
    w = n + 1
    order = np.argsort(max_ttf_list)
    vals, cum = max_ttf_list[order], np.cumsum(w[order])
    return __time_fraction(ttf) * float(vals[np.searchsorted(cum, cum[-1] / 2)])

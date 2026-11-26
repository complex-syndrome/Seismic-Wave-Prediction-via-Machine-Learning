import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def get_splits(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> list:
    cv = GroupKFold(n_splits=len(np.unique(groups)))
    return list(cv.split(X, y, groups))

from enum import Enum, member

import numpy as np
from scipy import stats


class FeatureDef:
    """
    Data feature calculation functions
    """

    @staticmethod
    def abs_min(abs: np.ndarray):
        return abs.min()

    @staticmethod
    def abs_max(abs: np.ndarray):
        return abs.max()

    @staticmethod
    def abs_mean(abs: np.ndarray):
        return abs.mean()

    @staticmethod
    def mad(data: np.ndarray):
        """Mean absolute deviation"""
        return np.median(np.abs(data - np.median(data)))

    @staticmethod
    def percentile(f: dict, arr: np.ndarray):
        """To tell apart min / max"""
        for q in (1, 5, 25, 50, 75, 95, 99):
            f[f"q{q}"] = np.percentile(arr, q)


class Features(Enum):
    mean = member(np.mean)
    median = member(np.median)
    std = member(np.std)
    min = member(np.min)
    max = member(np.max)
    skew = member(stats.skew)
    kurt = member(stats.kurtosis)
    abs_min = member(FeatureDef.abs_min)
    abs_max = member(FeatureDef.abs_max)
    abs_mean = member(FeatureDef.abs_mean)
    mad = member(FeatureDef.mad)
    percentile = member(FeatureDef.percentile)

    def __call__(self, *args, **kwargs):
        return self.value(*args, **kwargs)


class FeatureBuilder:
    """
    Builder for data features
    """

    def __init__(self, data: np.ndarray):
        self.data: np.ndarray = data
        self.operations: set[Features] = set()
        self.result: dict = {}

    def build(self) -> dict:
        data_abs = np.abs(self.data)
        for op in self.operations:
            match op:
                case Features.abs_min:
                    self.result[op.name] = op.value(data_abs)

                case Features.abs_max:
                    self.result[op.name] = op.value(data_abs)

                case Features.abs_mean:
                    self.result[op.name] = op.value(data_abs)

                case Features.percentile:
                    op.value(self.result, self.data)

                case _:
                    self.result[op.name] = op.value(self.data)

        return self.result

    def apply(self, *features: set[Features]):
        self.operations.union(features)
        return self.build()

    def mean(self):
        self.operations.add(Features.mean)
        return self

    def median(self):
        self.operations.add(Features.median)
        return self

    def std(self):
        self.operations.add(Features.std)
        return self

    def min(self):
        self.operations.add(Features.min)
        return self

    def max(self):
        self.operations.add(Features.max)
        return self

    def skew(self):
        self.operations.add(Features.skew)
        return self

    def kurt(self):
        self.operations.add(Features.kurt)
        return self

    def abs_min(self):
        self.operations.add(Features.abs_min)
        return self

    def abs_max(self):
        self.operations.add(Features.abs_max)
        return self

    def abs_mean(self):
        self.operations.add(Features.abs_mean)
        return self

    def mad(self):
        self.operations.add(Features.mad)
        return self

    def percentile(self):
        self.operations.add(Features.percentile)
        return self


# Notes:
# Kurtosis
# WIKI: As a departure from normality, a : 'degree of flat-toppedness which is greater or less than that of the normal curve'
# DEF: How much of variance comes from large spikes rather than steady fluctuation
# Skew + Kurtosis => To tell apart std
# http://www.columbia.edu/~ld208/psymeth97.pdf

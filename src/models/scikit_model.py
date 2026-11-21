from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from alive_progress import alive_bar
from joblib.parallel import Parallel, delayed

from utils.consts import CACHE, CONFIG, PARALLEL_MODE, SEG, SUBMISSION
from utils.features import FeatureBuilder
from utils.file_io.dataset import read_csv
from utils.file_io.io import create_submission_csv, get_all_csvs


class ScikitModel(ABC):
    def transform_fn(self, x):
        return x

    def __init__(self):
        """
        Provide default values
        """
        self.model = None

    @abstractmethod
    def train(self):
        """
        How to train the model.
        Sets the model and transform_fn for self
        """

    def features(self, data: np.ndarray) -> dict:
        """
        Feature generator for models to train on.

        :param data: Raw acoustic_data
        :return: Dictionary of features
        """
        # Remember to do --no-cache when altering features
        data = data.astype(np.float64)
        f = (
            FeatureBuilder(data)
            .mean()
            .std()
            .min()
            .max()
            .median()
            .skew()
            .kurt()
            .abs_mean()
            .abs_max()
            .mad()
            .percentile()
            .build()
        )

        for k in (10_000, 50_000):
            for name, chunk in (("first", data[:k]), ("last", data[-k:])):
                f[f"std_{name}_{k}"] = chunk.std()
                f[f"mean_{name}_{k}"] = chunk.mean()
                f[f"absmax_{name}_{k}"] = np.abs(chunk).max()
        return f

    def run(self):
        """
        Run the model
        """
        self.train()
        self.submit()

    def submit(self):
        """
        Create a submission.csv that is kaggle format compatible.

        :param model Any: Model to use to predict
        :param transform Callable(x): Function to transform features after test data extraction, defaults to identity(x) if None
        """
        if self.model is None:
            raise ValueError("Model not found. Did you train() the model?")

        def _extract(file):
            return self.features(np.array(pd.read_csv(file)["acoustic_data"].values))

        files = get_all_csvs(dir_=CONFIG.test_dir)

        with alive_bar(len(files), title="Extracting submission features...") as bar:
            results = Parallel(n_jobs=-1, prefer=PARALLEL_MODE, return_as="generator")(
                delayed(_extract)(file) for file in files
            )
            rows = []
            for r in results:
                rows.append(r)
                bar()

        Xt = self.transform_fn(pd.DataFrame(rows))
        predictions = pd.DataFrame(
            {
                "seg_id": [f.stem for f in files],
                "time_to_failure": np.asarray(self.model.predict(Xt)).reshape(-1),
            }
        )

        f = Path(SUBMISSION) / f"submission_{self.__class__.__name__}.csv"
        create_submission_csv(f, predictions)

    def read_csv(self, stride: int = SEG):
        """
        Uses / Records to cache or reads dataset csv

        :param stride: see _read_csv()
        """
        cache = Path(CACHE) / f"cache_{self.__class__.__name__}_{stride}.pkl"

        # Load if allows
        if CONFIG.use_cache and cache.is_file():
            return joblib.load(cache)
        data = self._read_csv(stride)
        # Don't override
        if CONFIG.use_cache:
            joblib.dump(data, cache)

        return data

    def _read_csv(self, stride: int):
        """
        Reads dataset csv

        :param stride: Segmentation window
        """
        ad, ttf = read_csv(path=CONFIG.train_file)

        n = len(ad) // stride  # Don't process the final partial buffer (if exists)

        # View-only no copy, convert to (n, stride) for dask parallel
        # 629_145_480 / 150_000 == 4194 ==> (4194, 150_000)
        X_window = ad[: n * stride].reshape(n, stride)

        with alive_bar(len(X_window), title="Computing features...") as bar:
            results = Parallel(n_jobs=-1, prefer=PARALLEL_MODE, return_as="generator")(
                delayed(self.features)(w) for w in X_window
            )
            rows = []
            for r in results:
                rows.append(r)
                bar()

        # Calculate features before parsing to X
        X = pd.DataFrame(rows)

        # Start: Last index of window 0
        # Stop: Till end of window (not end of df)
        # Step: One whole window each time
        y = ttf[stride - 1 : n * stride : stride]

        jumps = np.flatnonzero(np.diff(ttf) > 0.5)
        seg_end_rows = np.arange(len(X)) * stride + (stride - 1)
        groups = np.searchsorted(jumps, seg_end_rows)

        # Should be 16 cycles in train.csv
        print(len(jumps), "cycle resets found")
        print("Groups at: ", np.bincount(groups))

        return X, y, groups

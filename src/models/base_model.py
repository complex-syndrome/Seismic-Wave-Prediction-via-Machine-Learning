from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd
from alive_progress import alive_bar
from joblib.parallel import Parallel, delayed

from utils.config import CONFIG
from utils.consts import N_JOBS, PARALLEL_MODE
from utils.features.get_features import all_features
from utils.file_io.features_cache import cache_rw
from utils.file_io.io import create_submission_csv, list_all_csvs
from utils.file_io.raw_dataset import load_raw
from utils.log import log_simple


class BaseModel(ABC):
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

    @abstractmethod
    def plot(self):
        """
        How to plot the model.
        """

    def features(self, data: np.ndarray) -> dict:
        """
        Feature generator for models to train on.

        :param data: Raw acoustic_data
        :return: Dictionary of features
        """
        # Remember to do --no-cache when altering features
        return all_features(data)

    def run(self):
        """
        Run the model
        """
        self.train()
        self.plot()
        self.submit()

    def compute_features(self):
        """
        Load or compute dataset features
        """
        cache_path = (
            Path(CONFIG.cache_dir)
            / f"cache_{self.__class__.__name__}_window_{CONFIG.window_len}_train_features.pkl"
        )

        return cache_rw(cache_path=cache_path, data_fn=self._compute_features)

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

        def _generate_features():
            with alive_bar(
                len(files), title="Extracting submission features..."
            ) as bar:
                results = Parallel(
                    n_jobs=N_JOBS, prefer=PARALLEL_MODE, return_as="generator"
                )(delayed(_extract)(file) for file in files)
                rows = []
                for r in results:
                    rows.append(r)
                    bar()
            return pd.DataFrame(rows)

        files = list_all_csvs(dir_=CONFIG.test_dir)

        # Load cache if allows
        cache_path = (
            Path(CONFIG.cache_dir)
            / f"cache_{self.__class__.__name__}_submission_features.pkl"
        )
        Xt = cache_rw(cache_path=cache_path, data_fn=_generate_features)
        Xt = self.transform_fn(Xt)

        predictions = pd.DataFrame(
            {
                "seg_id": [f.stem for f in files],
                "time_to_failure": np.asarray(self.model.predict(Xt)).reshape(-1),
            }
        )

        f = Path(CONFIG.submission_dir) / f"submission_{self.__class__.__name__}.csv"
        create_submission_csv(f, predictions)

    def _compute_features(self):
        """
        Computes featuures for dataset

        :param stride: Segmentation window
        """
        ad, ttf = load_raw()
        stride = CONFIG.window_len

        n = len(ad) // stride  # No need to process the final partial buffer (if exists)

        # Start: Last index of window 0
        # Stop: Till end of window (not end of df)
        # Step: One whole window each time
        y = ttf[stride - 1 : n * stride : stride].copy()
        jumps = np.flatnonzero(np.diff(ttf) > 0.5)
        del ttf

        # View-only no copy, convert to (n, stride) for dask parallel
        # 629_145_480 / 150_000 == 4194 ==> (4194, 150_000)
        X_window = ad[: n * stride].reshape(n, stride)

        with alive_bar(len(X_window), title="Computing features...") as bar:
            results = Parallel(
                n_jobs=N_JOBS, prefer=PARALLEL_MODE, return_as="generator"
            )(delayed(self.features)(w) for w in X_window)
            rows = []
            for r in results:
                rows.append(r)
                bar()

        # Calculate features before parsing to X
        X = pd.DataFrame(rows)

        seg_end_rows = np.arange(len(X)) * stride + (stride - 1)
        groups = np.searchsorted(jumps, seg_end_rows)

        # Should be 16 cycles in train.csv
        log_simple(len(jumps), "cycle resets found")
        log_simple("Groups at: ", np.bincount(groups))

        return X, y, groups

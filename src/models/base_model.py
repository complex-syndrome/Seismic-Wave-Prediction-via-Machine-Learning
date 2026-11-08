from abc import ABC, abstractmethod
from pathlib import Path

import dask.dataframe as dd
import joblib
import numpy as np
import pandas as pd
from dask.base import compute
from dask.diagnostics.progress import ProgressBar
from joblib.parallel import Parallel, delayed

from utils.consts import BLOCK_SIZE, CACHE, CONFIG, SEG, SUBMISSION


class BaseModel(ABC):
    def __init__(self, name: str, hyperparams: dict[str, list]):
        self.name = name
        self.hyperparams = hyperparams

    @abstractmethod
    def train(self):
        pass

    @abstractmethod
    def features(self, data: np.ndarray):
        pass

    def run(self):
        best = self.train()
        self.submit(best)

    def submit(self, model):
        submission_dir = Path(SUBMISSION)
        submission_dir.mkdir(parents=True, exist_ok=True)

        # 150_000 samples to predict per test.csv
        files = [file for file in CONFIG.test_dir.iterdir() 
                 if file.is_file() and file.suffix == ".csv"]

        Xt = pd.DataFrame([
            self.features(np.array(pd.read_csv(f)["acoustic_data"].values))
            for f in files
        ])
        Xt = Xt[list(model.feature_names_in_)] # Scikit requires ordering

        sub = pd.DataFrame({
            "seg_id": [f.stem for f in files], 
            "time_to_failure": model.predict(Xt)
        })

        f = submission_dir / f"submission_{self.__class__.__name__}.csv"
        sub.to_csv(f, index=False)
        print(f"Submission csv created at {f}.")

    def read_csv(self, stride: int = SEG):
        cache_dir = Path(CACHE)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = cache_dir / f"cache_{self.__class__.__name__}_{stride}.pkl"

        # Load if allows
        if CONFIG.use_cache and cache.is_file():
            return joblib.load(cache)
        data = self._read_csv(stride)

        # Don't override
        if CONFIG.use_cache:
            joblib.dump(data, cache)

        return data

    def _read_csv(self, stride: int):
        # Parallel execution (for me 1m30s => 10s so very fast)
        ddf = dd.read_csv(CONFIG.train_file, blocksize=BLOCK_SIZE, 
                        dtype={"acoustic_data": np.int16, "time_to_failure": np.float64})

        with ProgressBar(): 
            x, ttf = compute(
                ddf["acoustic_data"].to_dask_array(),
                ddf["time_to_failure"].to_dask_array()
            )

        n = len(x) // stride  # Don't process the final partial buffer (if exists)

        # View-only no copy, covert to (n, stride)
        # 629_145_480 / 150_000 == 4194 ==> (4194, 150_000)
        X_window = x[:n * stride].reshape(n, stride)
        rows = Parallel(n_jobs=-1, prefer="threads")(
                # Suitable to use threads for np functions
                delayed(self.features)(w) for w in X_window
        )

        # Calculate features before parsing to X
        X = pd.DataFrame(rows)
        
        # Start: Last index of window 0
        # Stop: Till end of window (not end of df)
        # Step: One whole window each time
        y = ttf[stride - 1 : n * stride : stride]

        jumps = np.flatnonzero(np.diff(ttf) > .5)
        seg_end_rows = np.arange(len(X)) * stride + (stride - 1)
        groups = np.searchsorted(jumps, seg_end_rows)

        # Should be 16 cycles in train.csv
        print(len(jumps), "cycle resets found")
        print("Groups at: ", np.bincount(groups))  

        return X, y, groups

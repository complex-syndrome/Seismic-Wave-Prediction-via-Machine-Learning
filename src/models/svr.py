
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from models.base_model import BaseModel
from utils.features import FeatureBuilder


class SVRModel(BaseModel):
    def features(self, data: np.ndarray) -> dict:
        f: dict = FeatureBuilder(data) \
            .mean().std().min().max() \
            .abs_mean().abs_max() \
            .skew().kurt() \
            .percentile() \
            .build() \
        
        # Higher overview for explaining energy and bursts on a longer timescale
        # Remember data no. = 629_145_480, batch_size = CHUNK_SIZE (10_000_000)
        for n in (1000, 10000):
            std_chunks = data[: len(data) // n * n].reshape(-1, n).std(axis=1)
            f[f"chunk{n}_std_mean"] = std_chunks.mean()
            f[f"chunk{n}_std_max"] = std_chunks.max()
            f[f"chunk{n}_std_min"] = std_chunks.min()

        # Fast-Fourier transform (Set default energy to remove bias from std)
        mag = np.abs(np.fft.rfft(data))
        bands = np.array_split(mag, 6)
        for i, b in enumerate(bands):
            f[f"fft_band{i}_mean"] = b.mean()
            f[f"fft_band{i}_std"] = b.std()
        return f


    def train(self):
        X, y, groups = self.read_csv()
        print(f"{len(X)} segments, {X.shape[1]} features")

        # StandardScaler normalizes all data to mean 0 std 1
        pipeline = make_pipeline(StandardScaler(), SVR(kernel="rbf"))

        # Cross train and validation
        cv = GroupKFold(n_splits=4) # len(svr__C) * CV_SPLITS (4)
        gs = GridSearchCV(pipeline, self.hyperparams, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1, verbose=1) # -MAE because of scikit-learn maximizing scores
        gs.fit(X, y, groups=groups)

        print("Best params:", gs.best_params_) 
        print("CV MAE:", -gs.best_score_)
        print("Baseline (predict mean) MAE:", mean_absolute_error(y, np.full_like(y, y.mean())))
        # Should be larger than CV MAE

        # For micro-optimizations
        # print("CV Results:\n", gs.cv_results_)
        return gs.best_estimator_.fit(X, y)

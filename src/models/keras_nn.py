from abc import ABC, abstractmethod
from typing import ClassVar

import keras
import numpy as np
import pandas as pd
import shap
from alive_progress import alive_bar
from keras.losses import mean_absolute_error
from optuna import Trial, TrialPruned

from models.base_model import BaseModel
from utils.config import CONFIG
from utils.consts import SEED
from utils.log import log_simple
from utils.plots import PlotResults
from utils.train import get_splits


class KerasNN(BaseModel, ABC):
    params: ClassVar[dict] = {}

    @abstractmethod
    def _make_model(self, X, params: dict | None = None):
        raise NotImplementedError

    @abstractmethod
    def _suggest(self, trial: Trial) -> dict:
        raise NotImplementedError

    def transform_fn(self, x) -> np.ndarray:
        x = np.asarray(x, dtype="float32")
        return x.reshape(-1, 1, x.shape[1])  # (samples, timesteps=1, features)

    def train(self):
        X, y, _ = self.lazy_load_features()
        log_simple("Training model...", always_print=True)
        return self._fit(X, y, self.lazy_load_study().best_params)

    def objective(self, trial: Trial) -> float:
        X, y, groups = self.lazy_load_features()
        splits = get_splits(X, y, groups)
        params = self._suggest(trial)

        maes = []
        for fold, (tr, te) in enumerate(splits):
            m = self._fit(X.iloc[tr], y[tr], params, epochs=50)
            maes.append(mean_absolute_error(y[te], self._predict(m, X.iloc[te])))
            keras.backend.clear_session()

            trial.report(float(np.mean(maes)), fold)
            if trial.should_prune():
                raise TrialPruned()
        return float(np.mean(maes))

    def generate_plot_results(self) -> PlotResults:
        X, y, groups = self.lazy_load_features(no_process_ttf=True)
        study = self.lazy_load_study()

        ret = PlotResults(
            X=X,
            y=y,
            groups=groups,
            importance=self._permutation_importance(X, y),
            study=study,
        )

        splits = get_splits(X, y, groups)
        with alive_bar(
            len(splits), title="Generating plot data using cross-validation..."
        ) as bar:
            for fold, (tr, te) in enumerate(splits):
                m = self._fit(X.iloc[tr], y[tr], study.best_params)
                ret.pred[te] = self._predict(m, X.iloc[te])
                ret.fold[te] = fold

                # Simple shap
                predict_fn = lambda data: np.asarray(
                    self._predict(m, pd.DataFrame(data, columns=X.columns))
                ).ravel()
                bg = shap.kmeans(X.iloc[tr], 30)
                explainer = shap.KernelExplainer(predict_fn, bg)
                sv = explainer.shap_values(X.iloc[te], nsamples=200, silent=True)
                ret.shap_values[te] = np.squeeze(sv)

                keras.backend.clear_session()
                bar()
        return ret

    def _fit(self, X, y, params: dict | None = None, epochs: int = 200):
        p = {**self.params, **(params or {})}
        keras.utils.set_random_seed(SEED)
        model = self._make_model(X, p)
        model.fit(
            self.transform_fn(X),
            {"regressor": y, "classifier": (y < 0.5).astype("float32")},
            epochs=epochs,
            batch_size=p["batch_size"],
            validation_split=0.1,  # last 10% of rows, a contiguous block
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_regressor_mae",
                    mode="min",
                    patience=20,
                    restore_best_weights=True,
                ),
            ],
            verbose=CONFIG.verbose,
        )
        return keras.Model(model.input, model.get_layer("regressor").output)

    def _predict(self, model, X) -> np.ndarray:
        return model.predict(self.transform_fn(X), verbose=0).ravel()

    def _permutation_importance(self, X, y, n_rows=20_000, repeats=3) -> pd.Series:
        model = self.lazy_load_model()
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(X), min(n_rows, len(X)), replace=False)
        Xs, ys = X.iloc[idx], y[idx]
        base = mean_absolute_error(ys, self._predict(model, Xs))

        scores = {}
        with alive_bar(
            len(Xs.columns), title="Generating permutation importances..."
        ) as bar:
            for col in Xs.columns:
                deltas = []
                for _ in range(repeats):
                    Xp = Xs.copy()
                    Xp[col] = rng.permutation(Xp[col].to_numpy())
                    deltas.append(mean_absolute_error(ys, self._predict(model, Xp)) - base)
                scores[col] = float(np.mean(deltas))
                bar()
        return pd.Series(scores)

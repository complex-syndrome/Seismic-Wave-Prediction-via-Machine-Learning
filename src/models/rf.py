from typing import ClassVar

import numpy as np
import pandas as pd
import shap
from alive_progress import alive_bar
from optuna import Trial, TrialPruned
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
)

from models.base_model import BaseModel
from utils.consts import N_JOBS, SEED
from utils.plots import PlotResults
from utils.train import get_splits


class RFModel(BaseModel):
    params: ClassVar[dict] = {
        "n_estimators": 500,
        "criterion": "absolute_error",
        "bootstrap": True,
        "n_jobs": N_JOBS,
        "random_state": SEED,
    }

    def transform_fn(self, x):
        return x[list(self.lazy_load_model().feature_names_in_)]

    def train(self):
        super().train()
        X, y, _ = self.lazy_load_features()
        return self._make_model().fit(X, y)

    def objective(self, trial: Trial) -> float:
        X, y, groups = self.lazy_load_features()
        splits = get_splits(X, y, groups)
        params = {
            **RFModel.params,
            "max_depth": trial.suggest_int("max_depth", 3, 30),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30, log=True),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 40),
            "max_features": trial.suggest_float("max_features", 0.05, 1.0, log=True),
            "max_samples": trial.suggest_float("max_samples", 0.3, 1.0),
            "bootstrap": True,
            "n_jobs": N_JOBS,
            "random_state": SEED,
        }

        # No need to keep it large as n_estimator count does not change much
        params["n_estimators"] = 100

        maes = []
        for fold, (tr, te) in enumerate(splits):
            m = RandomForestRegressor(**params).fit(X.iloc[tr], y[tr])
            maes.append(mean_absolute_error(y[te], m.predict(X.iloc[te])))
            trial.report(float(np.mean(maes)), fold)
            if trial.should_prune():
                raise TrialPruned()
        return float(np.mean(maes))

    def generate_plot_results(self) -> PlotResults:
        model = self.lazy_load_model()
        X, y, groups = self.lazy_load_features(no_process_ttf=True)
        study = self.lazy_load_study()

        ret = PlotResults(
            X=X,
            y=y,
            groups=groups,
            importance=pd.Series(
                model.feature_importances_, index=model.feature_names_in_
            ),
            study=study,
        )

        splits = get_splits(X, y, groups)

        with alive_bar(
            len(splits), title="Generating plot data using cross-validation..."
        ) as bar:
            for fold, (tr, te) in enumerate(splits):
                m = self._make_model().fit(X.iloc[tr], y[tr])
                ret.pred[te] = m.predict(X.iloc[te])
                ret.fold[te] = fold
                ret.shap_values[te] = shap.TreeExplainer(m).shap_values(X.iloc[te])
                bar()
        return ret

    def _make_model(self):
        return RandomForestRegressor(
            **RFModel.params,
            **self.lazy_load_study().best_params,
        )

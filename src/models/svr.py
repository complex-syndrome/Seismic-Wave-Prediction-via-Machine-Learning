from typing import ClassVar

import numpy as np
import pandas as pd
import shap
from alive_progress import alive_bar
from optuna import Trial, TrialPruned
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from models.base_model import BaseModel
from utils.consts import N_JOBS, SEED
from utils.plots import PlotResults
from utils.train import get_splits


class SVRModel(BaseModel):
    params: ClassVar[dict] = {"kernel": "rbf"}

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
            # Kernel: Line (Although able to permute through it also, however takes a long long time to compute and actually rbf is good enough already)
            # [C] Regularization (high number less tolerance)
            # Gamma (Smoothness of decision boundary, Large will overfit)
            # Epsilon (tube penalty width, within tube no penalty)
            **SVRModel.params,
            "C": trial.suggest_float("C", 0.1, 100, log=True),
            "gamma": trial.suggest_float("gamma", 1e-4, 1e-1, log=True),
            "epsilon": trial.suggest_float("epsilon", 0.01, 2.0, log=True),
        }
        maes = []
        for fold, (tr, te) in enumerate(splits):
            m = self._make_pipeline(SVR(**params))
            m.fit(X.iloc[tr], y[tr])
            maes.append(mean_absolute_error(y[te], m.predict(X.iloc[te])))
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
            importance=pd.Series(dtype=float),
            study=study,
        )

        imps = []
        splits = get_splits(X, y, groups)
        with alive_bar(
            len(splits), title="Generating plot data using cross-validation..."
        ) as bar:
            for fold, (tr, te) in enumerate(splits):
                m = self._make_model().fit(X.iloc[tr], y[tr])
                ret.pred[te] = m.predict(X.iloc[te])
                ret.fold[te] = fold

                background = shap.kmeans(X.iloc[tr], 30)
                predict_fn = lambda d: m.predict(pd.DataFrame(d, columns=X.columns))
                explainer = shap.KernelExplainer(predict_fn, background)
                sv = explainer.shap_values(X.iloc[te], nsamples=200, silent=True)
                ret.shap_values[te] = np.asarray(sv).reshape(len(te), X.shape[1])

                r = permutation_importance(
                    m,
                    X.iloc[te],
                    y[te],
                    scoring="neg_mean_absolute_error",
                    n_repeats=3,
                    random_state=SEED,
                    n_jobs=N_JOBS,
                )
                imps.append(
                    r.importances_mean  # pyright: ignore[reportAttributeAccessIssue]
                )
                bar()
        ret.importance = pd.Series(np.mean(imps, axis=0), index=X.columns)
        return ret

    def _make_pipeline(self, model: SVR) -> Pipeline:
        # StandardScaler normalizes all data to mean 0 std 1
        return make_pipeline(StandardScaler(), model)

    def _make_model(self) -> Pipeline:
        return self._make_pipeline(
            SVR(**SVRModel.params, **self.lazy_load_study().best_params)
        )

from typing import ClassVar

import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from alive_progress import alive_bar
from optuna import TrialPruned
from sklearn.metrics import mean_absolute_error

from models.base_model import BaseModel
from utils.consts import DEVICE, N_JOBS, SEED
from utils.plots import PlotResults
from utils.train import get_splits


class XGBoostModel(BaseModel):
    params: ClassVar[dict] = {
        "boosting": "gbdt",
        "objective": "reg:absoluteerror",
        "eval_metric": "mae",
        "verbosity": 0,
        "nthread": N_JOBS,
        "device": DEVICE,
        "seed": SEED,
    }

    def transform_fn(self, x):
        return xgb.DMatrix(x, feature_names=self.lazy_load_model().feature_names)

    def objective(self, trial: optuna.Trial) -> float:
        params = {
            **XGBoostModel.params,
            "eta": trial.suggest_float("eta", 0.01, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float(
                "min_child_weight", 1, 30, log=True
            ),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 50, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        }

        X, y, groups = self.lazy_load_features()
        splits = get_splits(X, y, groups)
        maes, rounds = [], []
        for fold, (tr, te) in enumerate(splits):
            dtr = xgb.DMatrix(X.iloc[tr], label=y[tr])
            dte = xgb.DMatrix(X.iloc[te], label=y[te])
            m = xgb.train(
                params=params,
                dtrain=dtr,
                evals=[(dte, "valid")],
                num_boost_round=20000,
                early_stopping_rounds=200,
                verbose_eval=False,
            )
            pred = m.predict(dte, iteration_range=(0, m.best_iteration + 1))
            maes.append(mean_absolute_error(y[te], pred))
            rounds.append(m.best_iteration + 1)
            trial.report(float(np.mean(maes)), fold)
            if trial.should_prune():
                raise TrialPruned()
        trial.set_user_attr("n_rounds", int(np.median(rounds)))
        return float(np.mean(maes))

    def train(self):
        super().train()
        X, y, _ = self.lazy_load_features()
        dtrain = xgb.DMatrix(data=X, label=y, feature_names=list(X.columns))
        return self._make_model(dtrain)

    def generate_plot_results(self) -> PlotResults:
        model = self.lazy_load_model()
        study = self.lazy_load_study()
        X, y, groups = self.lazy_load_features(no_process_ttf=True)

        _imp = model.get_score(importance_type="gain")
        imp = pd.Series(_imp).reindex(X.columns).fillna(0.0)

        ret = PlotResults(
            X=X,
            y=y,
            groups=groups,
            importance=imp,
            study=study,
        )
        splits = get_splits(X, y, groups)
        with alive_bar(
            len(splits), title="Generating plot data using cross-validation..."
        ) as bar:
            for fold, (tr, te) in enumerate(splits):
                dtrain = xgb.DMatrix(X.iloc[tr], label=y[tr])
                m = self._make_model(dtrain)
                ret.pred[te] = m.predict(xgb.DMatrix(X.iloc[te]))
                ret.fold[te] = fold
                ret.shap_values[te] = shap.TreeExplainer(m).shap_values(X.iloc[te])
                bar()
        return ret

    def _get_best(self):
        study = self.lazy_load_study()
        params = {**XGBoostModel.params, **study.best_params}
        n_rounds = int(study.best_trial.user_attrs["n_rounds"] * 1.1)
        return params, n_rounds

    def _make_model(self, dtrain: xgb.DMatrix):
        params, n_rounds = self._get_best()
        return xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=n_rounds,
        )

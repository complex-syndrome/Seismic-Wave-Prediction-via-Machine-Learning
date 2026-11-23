import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from models.base_model import BaseModel
from utils.consts import SEED
from utils.log import log_simple

LGBM_PARAMS = {
    "num_leaves": 128,
    "min_data_in_leaf": 79,
    "objective": "gamma",
    "max_depth": -1,
    "learning_rate": 0.01,
    "boosting": "gbdt",
    "bagging_freq": 5,
    "bagging_fraction": 0.8126672064208567,
    "bagging_seed": 11,
    "metric": "mae",
    "verbosity": -1,
    "reg_alpha": 0.1302650970728192,
    "reg_lambda": 0.3603427518866501,
    "feature_fraction": 0.1,
}


class LGBMModel(BaseModel):
    def train(self):
        X, y, groups = self.compute_features()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=SEED
        )

        model = lgb.LGBMRegressor(**LGBM_PARAMS, n_estimators=50000, n_jobs=-1)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_train, y_train), (X_test, y_test)],
            eval_names=["train", "valid_data"],
            eval_metric="mae",
            callbacks=[
                lgb.early_stopping(stopping_rounds=200),
                lgb.log_evaluation(period=500),
            ],
        )

        y_pred_train = model.predict(X_train, num_iteration=model.best_iteration_)
        y_pred_valid = model.predict(X_test, num_iteration=model.best_iteration_)

        train_mae = mean_absolute_error(y_train, y_pred_train)
        valid_mae = mean_absolute_error(y_test, y_pred_valid)
        log_simple(f"Train MAE: {train_mae:.4f}")
        log_simple(f"Valid MAE: {valid_mae:.4f}")

        self.model = model

    def plot(self):
        return super().plot()

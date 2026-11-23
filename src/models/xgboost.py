import xgboost as xgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from models.base_model import BaseModel
from utils.consts import SEED
from utils.log import log_simple

XGB_PARAMS = {
    "eta": 0.03,
    "max_depth": 10,
    "subsample": 0.9,
    "objective": "reg:linear",
    "eval_metric": "mae",
    "silent": True,
    "nthread": 4,
}


class XGBoostModel(BaseModel):
    def transform_fn(self, x):
        if self.model is None:
            raise ValueError("Model not found. Did you train() the model?")
        return xgb.DMatrix(x, feature_names=self.model.feature_names)

    def train(self):
        X, y, groups = self.compute_features()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=SEED
        )

        train_data = xgb.DMatrix(
            data=X_train, label=y_train, feature_names=list(X.columns)
        )
        valid_data = xgb.DMatrix(
            data=X_test, label=y_test, feature_names=list(X.columns)
        )

        watchlist = [(train_data, "train"), (valid_data, "valid_data")]
        model = xgb.train(
            dtrain=train_data,
            num_boost_round=20000,
            evals=watchlist,
            early_stopping_rounds=200,
            verbose_eval=500,
            params=XGB_PARAMS,
        )
        y_pred_train = model.predict(
            train_data, iteration_range=(0, model.best_iteration + 1)
        )
        y_pred_test = model.predict(
            valid_data, iteration_range=(0, model.best_iteration + 1)
        )
        train_mae = mean_absolute_error(y_train, y_pred_train)
        valid_mae = mean_absolute_error(y_test, y_pred_test)
        log_simple(f"Train MAE: {train_mae:.4f}")
        log_simple(f"Valid MAE: {valid_mae:.4f}")

        # self.plot(y_test, y_pred_test, title="Validation")
        # self.plot(y_train, y_pred_train, title="Train")
        self.model = model

    # def plot(self, y_true, y_pred, title):
    #     y_true = np.asarray(y_true)
    #     y_pred = np.asarray(y_pred)
    #     residuals = y_true - y_pred
    #
    #     fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    #
    #     # Predicted vs actual
    #     axes[0].scatter(y_true, y_pred, alpha=0.4, s=10)
    #     lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    #     axes[0].plot(lims, lims, "r--", label="Perfect prediction")
    #     axes[0].set_xlabel("Ground truth")
    #     axes[0].set_ylabel("Prediction")
    #     axes[0].set_title(f"{title}: predicted vs actual")
    #     axes[0].legend()
    #
    #     # Residuals
    #     axes[1].scatter(y_pred, residuals, alpha=0.4, s=10)
    #     axes[1].axhline(0, color="r", linestyle="--")
    #     axes[1].set_xlabel("Prediction")
    #     axes[1].set_ylabel("Residual (truth - prediction)")
    #     axes[1].set_title(f"{title}: residuals")
    #
    #     plt.tight_layout()
    #
    #     plt.savefig(f"{title}.png")
    #     log_simple("Saved graph")
    def plot(self):
        return super().plot()

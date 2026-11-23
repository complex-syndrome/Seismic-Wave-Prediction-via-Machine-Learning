import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from models.base_model import BaseModel
from utils.log import log_simple

# svr__hyperparams = {
#     "svr__C": [0.5, 1, 3, 10, 30],
#     "svr__gamma": ["scale", 0.01, 0.003, 0.001],
#     "svr__epsilon": [0.1, 0.5],
# }

# [C] Regularization (high number less tolerance)
# Gamma (Smoothness of decision boundary, Large will overfit)
# Epsilon (tube penalty width, within tube no penalty)
svr_hyperparams = {
    "svr__C": [3],
    "svr__gamma": ["scale", 0.01],
    "svr__epsilon": [0.5],
}
# Best params: {'svr__C': 3, 'svr__epsilon': 0.5, 'svr__gamma': 0.01}


class SVRModel(BaseModel):
    def transform_fn(self, x):
        if self.model is None:
            raise ValueError("Model not found. Did you train() the model?")
        return x[list(self.model.feature_names_in_)]

    def train(self):
        X, y, groups = self.compute_features()
        log_simple(f"{len(X)} segments, {X.shape[1]} features")

        # StandardScaler normalizes all data to mean 0 std 1
        pipeline = make_pipeline(StandardScaler(), SVR(kernel="rbf"))

        # Cross train and validation
        cv = GroupKFold(n_splits=4)  # len(svr__C) * CV_SPLITS (4)
        gs = GridSearchCV(
            pipeline,
            svr_hyperparams,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
            verbose=1,
        )  # -MAE because of scikit-learn maximizing scores
        gs.fit(X, y, groups=groups)

        log_simple("Best params:", gs.best_params_)
        log_simple("CV MAE:", -gs.best_score_)
        log_simple(
            "Baseline (predict mean) MAE:",
            mean_absolute_error(y, np.full_like(y, y.mean())),
        )
        # Should be larger than CV MAE

        # For micro-optimizations
        # log_simple("CV Results:\n", gs.cv_results_)
        model = gs.best_estimator_
        self.model = model.fit(X, y)
        # self.results = {"X": X, "y": y, "groups": groups, "pred": oof, "fold": fold_id}

    def plot(self):
        return super().plot()

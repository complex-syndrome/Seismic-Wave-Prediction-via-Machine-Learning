import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold

from models.scikit_model import ScikitModel
from utils.consts import SEED


class RFModel(ScikitModel):
    def transform_fn(self, x):
        if self.model is None:
            raise ValueError("Model not found. Did you train() the model?")
        return x[list(self.model.feature_names_in_)]

    def train(self):
        def make_rf(n_estimators: int):
            return RandomForestRegressor(
                n_estimators=n_estimators,
                criterion="absolute_error",
                max_depth=None,
                min_samples_leaf=3,
                max_features="sqrt",
                n_jobs=-1,
                random_state=SEED,
            )

        X, y, groups = self.read_csv()
        print(f"{len(X)} segments, {X.shape[1]} features")

        # Play for MAE
        cv = GroupKFold(n_splits=len(np.unique(groups)))
        maes = []
        for fold, (train, test) in enumerate(cv.split(X, y, groups)):
            model = make_rf(300).fit(X.iloc[train], y[train])
            mae = mean_absolute_error(y[test], model.predict(X.iloc[test]))
            maes.append(mae)
            held_out = sorted(np.unique(groups[test]).tolist())
            print(f"fold {fold}: MAE = {mae:.4f}  (held-out cycles: {held_out})")
        print(f"CV MAE: {np.mean(maes):.4f} +/- {np.std(maes):.4f}")

        # More trees, more accurate
        model = make_rf(500).fit(X, y)

        imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(
            ascending=False
        )
        print("\nTop 10 features:\n", imp.head(10))
        self.model = model
        return self

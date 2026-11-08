import numpy as np
from sklearn.ensemble import RandomForestRegressor

from models.base_model import BaseModel
from utils.features import FeatureBuilder


class RFModel(BaseModel):
    def features(self, data: np.ndarray) -> dict:
        data = data.astype(np.float64)
        f = FeatureBuilder(data) \
            .mean().std().min().max().median() \
            .skew().kurt() \
            .abs_mean().abs_max() \
            .mad().percentile() \
            .build()

        for k in (10_000, 50_000):
            for name, chunk in (("first", data[:k]), ("last", data[-k:])):
                f[f"std_{name}_{k}"] = chunk.std()
                f[f"mean_{name}_{k}"] = chunk.mean()
                f[f"absmax_{name}_{k}"] = np.abs(chunk).max()
        return f

    def train(self):
        def make_rf(n_estimators: int):
            return RandomForestRegressor(
                    n_estimators=n_estimators,
                    criterion="absolute_error",
                    max_depth=None,
                    min_samples_leaf=3,
                    max_features="sqrt",
                    n_jobs=-1,
                    random_state=42,
                )

        X, y, groups = self.read_csv()
        print(f"{len(X)} segments, {X.shape[1]} features")

        # # Play for MAE
        # cv = GroupKFold(n_splits=len(np.unique(groups)))
        # maes = []
        # for fold, (train, test) in enumerate(cv.split(X, y, groups)):
        #     rf = make_rf(300).fit(X.iloc[train], y[train])
        #     mae = mean_absolute_error(y[test], rf.predict(X.iloc[test]))
        #     maes.append(mae)
        #     held_out = sorted(np.unique(groups[test]).tolist())
        #     print(f"fold {fold}: MAE = {mae:.4f}  (held-out cycles: {held_out})")
        # print(f"CV MAE: {np.mean(maes):.4f} +/- {np.std(maes):.4f}")

        # More trees, more accurate
        rf = make_rf(500).fit(X, y)

        # imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
        # print("\nTop 10 features:\n", imp.head(10))
        return rf

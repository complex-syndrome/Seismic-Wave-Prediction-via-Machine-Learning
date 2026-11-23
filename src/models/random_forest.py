import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from models.base_model import BaseModel
from utils.config import CONFIG
from utils.consts import SEED
from utils.log import log_simple


class RFModel(BaseModel):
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

        X, y, groups = self.compute_features()
        log_simple(f"{len(X)} segments, {X.shape[1]} features")

        # Play for MAE
        cv = GroupKFold(n_splits=len(np.unique(groups)))
        maes = []
        oof = np.full(len(y), np.nan)  # out-of-fold predictions
        fold_id = np.full(len(y), -1)  # the fold each row was held out in

        for fold, (train, test) in enumerate(cv.split(X, y, groups)):
            model = make_rf(300).fit(X.iloc[train], y[train])

            pred = model.predict(X.iloc[test])
            oof[test] = pred

            mae = mean_absolute_error(y[test], model.predict(X.iloc[test]))
            maes.append(mae)

            held_out = sorted(np.unique(groups[test]).tolist())
            log_simple(f"fold {fold}: MAE = {mae:.4f}  (held-out cycles: {held_out})")
        log_simple(f"CV MAE: {np.mean(maes):.4f} +/- {np.std(maes):.4f}")

        # More trees, more accurate
        model = make_rf(500).fit(X, y)

        imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(
            ascending=False
        )
        log_simple("\nTop 10 features:\n", imp.head(10))
        self.model = model
        self.results = {"X": X, "y": y, "groups": groups, "pred": oof, "fold": fold_id}
        return self

    def plot(self):
        n = 15
        importances = pd.Series(
            self.model.feature_importances_, index=self.model.feature_names_in_
        )
        top = importances.nlargest(n).sort_values(ascending=True)

        fig, ax = plt.subplots(figsize=(8, 6))
        top.plot(kind="barh", color="skyblue", ax=ax)
        ax.set_title(f"Top {n} Feature Importances (Gini)")
        ax.set_xlabel("Importance")
        ax.set_ylabel("Feature")
        plt.tight_layout()

        d = CONFIG.plot_dir / self.__class__.__name__
        d.mkdir(parents=True, exist_ok=True)

        f = d / "feature_importance.png"
        plt.savefig(f)
        log_simple(f"Saved feature importance graph into {f}", verbose=True)

        f = d / "prediction_vs_true.png"
        r = self.results

        # 1. Truth vs prediction (scatter + y=x) and residual vs truth
        f = d / "pred_vs_true.png"
        y, p, g, fd, X = r["y"], r["pred"], r["groups"], r["fold"], r["X"]
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        ax[0].scatter(y, p, s=4, alpha=0.4)
        ax[0].plot([0, y.max()], [0, y.max()], "r--")
        ax[0].set(xlabel="true TTF", ylabel="pred TTF")
        ax[1].scatter(y, p - y, s=4, alpha=0.4)
        ax[1].axhline(0, c="r")
        ax[1].set(xlabel="true TTF", ylabel="residual")
        fig.savefig(f, dpi=120)
        plt.close(fig)

        # 2. Time-ordered view: truth and prediction along the file, cycle boundaries marked
        f = d / "timeline.png"
        fig, ax = plt.subplots(figsize=(16, 4))
        ax.plot(y, label="true", lw=1)
        ax.plot(p, label="pred", lw=1, alpha=0.7)
        for b in np.flatnonzero(np.diff(g)) + 1:
            ax.axvline(b, c="gray", ls=":")
        ax.legend()
        fig.savefig(f, dpi=120)
        plt.close(fig)

        f = d / "mae_folds.png"
        # 3. Per-fold and per-cycle MAE (shows which earthquakes the model fails on)
        fold_mae = [mean_absolute_error(y[fd == k], p[fd == k]) for k in np.unique(fd)]
        cyc_mae = [mean_absolute_error(y[g == c], p[g == c]) for c in np.unique(g)]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].bar(range(len(fold_mae)), fold_mae)
        ax[0].set_title("MAE per fold")
        ax[1].bar(range(len(cyc_mae)), cyc_mae)
        ax[1].set_title("MAE per cycle")
        fig.savefig(f, dpi=120)
        plt.close(fig)

        # 4. Regression metrics
        f = d / "metrics.md"
        lines = [
            "# Metrics",
            f"- MAE {mean_absolute_error(y, p):.4f}  ",
            f"- RMSE {mean_squared_error(y, p) ** .5:.4f}",
            f"- R2 {r2_score(y, p):.4f}",
        ]
        f.write_text("\n".join(lines))

        # 5. Classification view: "failure within thr seconds?"
        f = d / "confusion.png"
        thr = 1
        yt, yp = y < thr, p < thr
        print(
            f"acc {accuracy_score(yt, yp):.3f}  prec {precision_score(yt, yp, zero_division=0.0):.3f}  "
            f"rec {recall_score(yt, yp):.3f}  F1 {f1_score(yt, yp):.3f}  "
            f"ROC-AUC {roc_auc_score(yt, -p):.3f}  PR-AUC {average_precision_score(yt, -p):.3f}"
        )
        ConfusionMatrixDisplay(
            confusion_matrix(yt, yp), display_labels=["ok", "imminent"]
        ).plot()
        plt.savefig(f, dpi=120)
        plt.close()

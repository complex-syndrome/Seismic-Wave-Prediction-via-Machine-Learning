from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from optuna import Study
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


class PlotResults:
    def __init__(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        groups: np.ndarray,
        importance: pd.Series,
        study: Study,
        threshold: int = 1,
    ):
        self.X = X
        self.y = y
        self.groups = groups
        self.pred = np.full(len(y), np.nan)  # Out-of-fold predictions
        self.fold = np.full(len(y), -1)  # the fold each row was held out in
        self.importance = importance
        self.study = study
        self.threshold = threshold
        self.shap_values: np.ndarray = np.full(X.shape, np.nan)

    @property
    def yt(self):
        return self.y < self.threshold

    @property
    def yp(self):
        return self.pred < self.threshold

    def plt_feature_importance(self, dir_: Path, n: int = 15):
        top = self.importance.nlargest(n).sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(8, 6))
        top.plot(kind="barh", color="skyblue", ax=ax)
        ax.set_title(f"Top {n} Feature Importances (Gini)")
        ax.set_xlabel("Importance")
        ax.set_ylabel("Feature")
        plt.tight_layout()
        plt.savefig(dir_ / "feature_importance.png")
        plt.close(fig)

    def plt_ground_vs_prediction(self, dir_: Path):
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        ax[0].scatter(self.y, self.pred, s=4, alpha=0.4)
        ax[0].plot([0, self.y.max()], [0, self.y.max()], "r--")
        ax[0].set(xlabel="true TTF", ylabel="self.self.d TTF")
        ax[1].scatter(self.y, self.pred - self.y, s=4, alpha=0.4)
        ax[1].axhline(0, c="r")
        ax[1].set(xlabel="true TTF", ylabel="residual")
        fig.savefig(dir_ / "ground_vs_prediction.png", dpi=120)
        plt.close(fig)

    def plt_timeline(self, dir_: Path):
        fig, ax = plt.subplots(figsize=(16, 4))
        ax.plot(self.y, label="true", lw=1)
        ax.plot(self.pred, label="predictions", lw=1, alpha=0.7)
        for b in np.flatnonzero(np.diff(self.groups)) + 1:
            ax.axvline(b, c="gray", ls=":")
        ax.legend()
        fig.savefig(dir_ / "timeline.png", dpi=120)
        plt.close(fig)

    def plt_fold_maes(self, dir_: Path):
        fold_mae = [
            mean_absolute_error(self.y[self.fold == k], self.pred[self.fold == k])
            for k in np.unique(self.fold)
        ]
        cyc_mae = [
            mean_absolute_error(self.y[self.groups == c], self.pred[self.groups == c])
            for c in np.unique(self.groups)
        ]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].bar(range(len(fold_mae)), fold_mae)
        ax[0].set_title("MAE per fold")
        ax[1].bar(range(len(cyc_mae)), cyc_mae)
        ax[1].set_title("MAE per cycle")
        fig.savefig(dir_ / "fold_maes.png", dpi=120)
        plt.close(fig)

    def plt_confusion_matrix(self, dir_: Path):
        disp = ConfusionMatrixDisplay(
            confusion_matrix(self.yt, self.yp), display_labels=["ok", "imminent"]
        ).plot()
        disp.figure_.savefig(dir_ / "confusion_matrix.png", dpi=120)
        plt.close(disp.figure_)

    def write_metrics(self, dir_: Path):
        precision, recall, thresholds = precision_recall_curve(self.yt, -self.pred)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        best = np.argmax(f1[:-1])
        cutoff = -thresholds[best]  # cutoff in predicted seconds
        y_hat = (self.pred <= cutoff).astype(int)  # model says "quake soon"

        lines = [
            "# Best hyperparameters",
            f"- Best CV MAE: {self.study.best_value:.4f}",
            *[f"- {k}: {v}" for k, v in self.study.best_params.items()],
            "",
            "# Metrics",
            # How much predict diverts from ground (main metrics)
            f"- MAE {mean_absolute_error(self.y, self.pred):.4f}  ",
            f"- RMSE {mean_squared_error(self.y, self.pred) ** .5:.4f}",
            f"- R2 {r2_score(self.y, self.pred):.4f}",
            # Prediction metrics with cutoff (to check for false positives / negatives)
            f"- Cutoff {cutoff}",
            f"- Accuracy {accuracy_score(self.yt, y_hat)}",
            f"- Precision {precision_score(self.yt, y_hat)}",
            f"- Recall {recall_score(self.yt, y_hat)}",
            f"- F1 {f1_score(self.yt, y_hat)}",
            f"- ROC-AUC {roc_auc_score(self.yt, -self.pred):.3f}",  # Tell earthquake correctly from close / far
            f"- PR-AUC {average_precision_score(self.yt, -self.pred):.3f}",  # How much better is it from random guessing
        ]
        (dir_ / "metrics.md").write_text("\n".join(lines))

    def plt_shap_tree(self, dir_: Path):
        # Beeswarm summary
        shap.summary_plot(self.shap_values, self.X, show=False)
        plt.savefig(dir_ / "shap_beeswarm.png", dpi=200, bbox_inches="tight")
        plt.close()

        # Mean |SHAP| bar chart
        shap.summary_plot(self.shap_values, self.X, plot_type="bar", show=False)
        plt.savefig(dir_ / "shap_bar.png", dpi=200, bbox_inches="tight")
        plt.close()

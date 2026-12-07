import json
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
        floating_point: int = 4,
    ):
        self.X = X
        self.y = y
        self.groups = groups
        self.pred = np.full(len(y), np.nan)  # Out-of-fold predictions
        self.fold = np.full(len(y), -1)  # the fold each row was held out in
        self.importance = importance
        self.study = study
        self.threshold = threshold  # Label a sample as "quake imminent" if the true time-to-failure is under 1 second
        self.shap_values: np.ndarray = np.full(X.shape, np.nan)

        self.export_dict: dict = {}  # For exporting results (json)
        self.fp: int = floating_point

    @property
    def yt(self):  # if True = quake within 1 s (positive class) [np.ndarray]
        return self.y < self.threshold

    @property
    def yp(self):
        return self.pred < self.threshold

    def plt_feature_importance(self, dir_: Path, n: int = 15):
        if n != -1:
            top = self.importance.nlargest(n)
        else:
            top = self.importance
        top = top.sort_values(ascending=True)

        self.export_dict["feature_importance"] = top.to_dict()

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
        ax[0].set(xlabel="true TTF", ylabel="predicted TTF")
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

    def plt_cycle_maes(self, dir_: Path):
        cycle_mae = [  # Earthquake cycles cv mae, in this context: folds == cycles)
            mean_absolute_error(self.y[self.groups == c], self.pred[self.groups == c])
            for c in np.unique(self.groups)
        ]

        self.export_dict["cycle_mae"] = cycle_mae

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.bar(range(len(cycle_mae)), cycle_mae)
        ax.set_xlabel("Cycle")
        ax.set_ylabel("MAE")
        ax.set_xticks(range(len(cycle_mae)))

        ax.set_title("MAE per cycle")
        fig.savefig(dir_ / "fold_maes.png", dpi=120)
        plt.close(fig)

    def plt_confusion_matrix(self, dir_: Path):
        cm = confusion_matrix(self.yt, self.yp, labels=[True, False])
        disp = ConfusionMatrixDisplay(cm, display_labels=["True", "False"]).plot()
        disp.figure_.savefig(dir_ / "confusion_matrix.png", dpi=120)
        plt.close(disp.figure_)

    def write_metrics(self, dir_: Path):
        precision, recall, thresholds = precision_recall_curve(
            self.yt, -self.pred
        )  # These precision / recall returns array, use the specific function instead
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        best = np.argmax(f1[:-1])
        cutoff = -thresholds[best]  # cutoff in predicted seconds
        y_hat = (self.pred <= cutoff).astype(int)  # model says "quake soon"

        # This is more optimistic than normal mae, maybe due to SEED differences (did not limit it here as to uncover potential better hyperparameter options)
        best_cv_mae = self.study.best_value

        best_cv_params = self.study.best_params
        mae = mean_absolute_error(self.y, self.pred)
        rmse = mean_squared_error(self.y, self.pred) ** 0.5
        r2 = r2_score(self.y, self.pred)
        accuracy = accuracy_score(self.yt, y_hat)
        precision = precision_score(self.yt, y_hat)
        recall = recall_score(self.yt, y_hat)
        f1 = f1_score(self.yt, y_hat)
        roc_auc = roc_auc_score(self.yt, -self.pred)
        pr_auc = average_precision_score(self.yt, -self.pred)

        self.export_dict["best_cv_mae"] = best_cv_mae
        self.export_dict["best_cv_params"] = best_cv_params
        self.export_dict["mae"] = mae
        self.export_dict["rmse"] = rmse
        self.export_dict["r2"] = r2
        self.export_dict["cutoff"] = cutoff
        self.export_dict["accuracy"] = accuracy
        self.export_dict["precision"] = precision
        self.export_dict["recall"] = recall
        self.export_dict["f1"] = f1
        self.export_dict["roc_auc"] = roc_auc
        self.export_dict["pr_auc"] = pr_auc

        lines = [
            "# Best hyperparameters",
            f"- Best CV MAE: {best_cv_mae}",
            *[f"- {k}: {v}" for k, v in best_cv_params.items()],
            "",
            "# Metrics",
            # How much predict diverts from ground (main metrics)
            f"- MAE {round(mae, self.fp)}",
            f"- RMSE {round(rmse, self.fp)}",
            f"- R2 {round(r2, self.fp)}",
            # Prediction metrics with cutoff to check for false positives / negatives
            f"- Cutoff {round(cutoff, self.fp)}",
            f"- Accuracy {round(accuracy, self.fp)}",
            f"- Precision {round(precision, self.fp)}",
            f"- Recall {round(recall, self.fp)}",
            f"- F1 {round(f1, self.fp)}",
            f"- ROC-AUC {round(roc_auc, self.fp)}",  # Tell earthquake correctly from close / far
            f"- PR-AUC {round(pr_auc, self.fp)}",  # How much better is it from random guessing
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

    def export_to_json(self, dir_: Path):
        ef = dir_ / "export.json"
        with open(ef, "w") as f:
            json.dump(self.export_dict, f)

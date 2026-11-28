from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import optuna
import pandas as pd
from alive_progress import alive_bar
from joblib.parallel import Parallel, delayed
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances,
    plot_slice,
)

from utils.config import CONFIG
from utils.consts import N_JOBS, PARALLEL_MODE, SEED, TUNE_TRIALS
from utils.features.get_features import even_more_features
from utils.file_io.features_cache import cache_rw
from utils.file_io.io import create_submission_csv, list_all_csvs
from utils.file_io.param_tuning import load_study
from utils.file_io.raw_dataset import load_raw
from utils.log import log_simple
from utils.plots import PlotResults
from utils.process_ttf import process_ttf


class BaseModel(ABC):
    def __init__(self):
        """
        Provide default values
        """
        self.__model = None
        self.__dataset = None
        self.__study = None
        self.__plot_results = None

    # Should implement
    def transform_fn(self, x):
        """
        transform: Function to transform features after data feature extraction to fit model.predict(...), defaults to identity(x) if None

        :param x: Data
        """
        return x

    # Must implement
    @abstractmethod
    def train(self) -> Any:
        """
        How to train the model.
        Caches are placed at CONFIG.cache_dir

        :return: model: Model to return
        """
        log_simple("Training model...", always_print=True)

    @abstractmethod
    def objective(self, trial: optuna.Trial) -> float:
        """
        Objective function for optuna tuning.
        """

    @abstractmethod
    def generate_plot_results(self) -> PlotResults:
        """
        Check PlotResults class for more info on what to return
        """
        log_simple("Generating plot results...", always_print=True)

    # No need to implement
    def run(self) -> None:
        """
        Run the model
        """
        self.__rm_tuning_results_if_needed()
        self._plot()
        self.submit()

    def _features(self, data: np.ndarray) -> dict:
        """
        Feature generator for models to train on.

        :param data: Raw acoustic_data
        :return: Dictionary of features
        """
        # Remember to do --no-cache when altering features,
        # or remove manually on CONFIG.cache_dir
        # Checkout utils/features/get_features for examples
        return even_more_features(data)
        # return solution2ndplace(data)

    def _tune(self) -> optuna.Study:
        """
        How to tune a model.
        Caches are placed at CONFIG.tune_dir

        :return: study: Return a complete study
        """
        log_simple(
            "Hyperparams not found, finding suitable hyperparams...", always_print=True
        )

        study = optuna.create_study(
            study_name=self.__class__.__name__,
            load_if_exists=True,
            storage=f"sqlite:///{CONFIG.study_storage}",
            direction="minimize",
            sampler=TPESampler(seed=SEED),
            pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=2),
        )
        study.optimize(self.objective, n_trials=TUNE_TRIALS, show_progress_bar=True)
        log_simple(f"Best CV MAE: {study.best_value:.4f}", always_print=True)
        log_simple(f"Best params: {study.best_params}", always_print=True)
        return study

    def _plot(self):
        """
        How to plot the model.
        Plots are generated at CONFIG.plot_dir
        """
        if CONFIG.no_plot:
            log_simple(
                "--no-plot flag found. Not generating plots for this run.",
                always_print=True,
            )
            return

        pr = self.lazy_load_plot_results()

        log_simple("Generating graphs and metrics...", always_print=True)
        d = CONFIG.plot_dir / self.__class__.__name__
        d.mkdir(parents=True, exist_ok=True)

        # Self-defined graphs (best effort basis)
        pr.plt_feature_importance(d / "feature_importance.png")
        pr.plt_ground_vs_prediction(d / "ground_vs_prediction.png")
        pr.plt_timeline(d / "timeline.png")
        pr.plt_fold_maes(d / "fold_maes.png")
        pr.plt_confusion_matrix(d / "confusion_matrix.png")
        pr.write_metrics(d / "metrics.md")

        # Optuna graphs
        study = pr.study
        plot_optimization_history(study).write_html(d / "opt_history.html")
        plot_param_importances(study).write_html(d / "opt_param_importance.html")
        plot_slice(study).write_html(d / "opt_slice.html")

    def submit(self):
        """
        Create a submission.csv that is kaggle format compatible.
        """
        if CONFIG.no_submit:
            log_simple(
                "--no-submit flag found. Not generating submissions.csv for this run.",
                always_print=True,
            )
            return

        model = self.lazy_load_model()

        log_simple("Generating submission.csv...", always_print=True)

        def _extract(file):
            return self._features(np.array(pd.read_csv(file)["acoustic_data"].values))

        def _generate_features():
            with alive_bar(
                len(files), title="Extracting submission features..."
            ) as bar:
                results = Parallel(
                    n_jobs=N_JOBS, prefer=PARALLEL_MODE, return_as="generator"
                )(delayed(_extract)(file) for file in files)
                rows = []
                for r in results:
                    rows.append(r)
                    bar()
            return pd.DataFrame(rows)

        files = list_all_csvs(dir_=CONFIG.test_dir)

        # Load cache if allows
        cache_path = (
            CONFIG.cache_dir / "cache_submission_features.pkl"
        )  # Calculate features once for all models
        Xt = cache_rw(
            cache_path=cache_path, data_fn=_generate_features
        )  # Features need to be regenerated
        Xt = self.transform_fn(Xt)

        f = CONFIG.submission_dir / f"submission_{self.__class__.__name__}.csv"

        predictions = pd.DataFrame(
            {
                "seg_id": [f.stem for f in files],
                "time_to_failure": np.asarray(model.predict(Xt)).reshape(-1),
            }
        )
        create_submission_csv(f, predictions)

    # Lazy fetches, use these to get model variables
    def lazy_load_features(
        self, no_process_ttf=False
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Load features (for training if not exists)

        :param: no_process_ttf: Does not need to process_ttf when plotting
        """

        if self.__dataset is None:
            cache_path = (
                CONFIG.cache_dir
                / f"cache_window_{CONFIG.window_len}_train_features.pkl"
            )
            X, y, groups = cache_rw(
                cache_path=cache_path, data_fn=self.__compute_features
            )
            if not no_process_ttf:
                y = process_ttf(y)
            self.__dataset = X, y, groups
        return self.__dataset

    def lazy_load_study(self) -> optuna.Study:
        if self.__study is None:
            self.__study = load_study(
                self.__class__.__name__, CONFIG.study_storage, self._tune
            )
        return self.__study

    def lazy_load_model(self):
        if self.__model is None:
            self.__model = self.train()
        return self.__model

    def lazy_load_plot_results(self):
        if self.__plot_results is None:
            self.__plot_results = self.generate_plot_results()
        return self.__plot_results

    def __compute_features(self) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Computes features for dataset
        """
        ad, ttf = load_raw()
        stride = CONFIG.window_len
        n = len(ad) // stride  # No need to process the final partial buffer (if exists)

        # Start: Last index of window 0
        # Stop: Till end of window (not end of df)
        # Step: One whole window each time
        y = ttf[stride - 1 : n * stride : stride].copy()
        jumps = np.flatnonzero(np.diff(ttf) > 0.5)
        del ttf

        # View-only no copy, convert to (n, stride) for dask parallel
        # 629_145_480 / 150_000 == 4194 ==> (4194, 150_000)
        X_window = ad[: n * stride].reshape(n, stride)

        with alive_bar(len(X_window), title="Computing features...") as bar:
            results = Parallel(
                n_jobs=N_JOBS, prefer=PARALLEL_MODE, return_as="generator"
            )(delayed(self._features)(w) for w in X_window)
            rows = []
            for r in results:
                rows.append(r)
                bar()

        # Calculate features before parsing to X
        X = pd.DataFrame(rows)

        seg_end_rows = np.arange(len(X)) * stride + (stride - 1)
        groups = np.searchsorted(jumps, seg_end_rows)

        # Should be 16 cycles in train.csv
        log_simple(len(jumps), "cycle resets found")
        log_simple("Groups at: ", np.bincount(groups))

        return X, y, groups

    def __rm_tuning_results_if_needed(self):
        """
        Removes old study for new re-tuning
        """
        if CONFIG.retune_models:
            log_simple(
                "`--retune` specified. Removing existing tuned history...",
                always_print=True,
            )
            try:
                optuna.delete_study(
                    study_name=self.__class__.__name__,
                    storage=f"sqlite:///{CONFIG.study_storage}",
                )
            except KeyError:
                pass

from collections.abc import Callable
from pathlib import Path

import optuna


def load_study(study_name: str, study_storage: Path, tune_fn: Callable) -> optuna.Study:
    try:
        study = optuna.load_study(
            study_name=study_name,
            storage=f"sqlite:///{study_storage}",
        )
        completed = [
            t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
        ]
        if not completed:
            study = None
    except KeyError:
        study = None

    return study or tune_fn()

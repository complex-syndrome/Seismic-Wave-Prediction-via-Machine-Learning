import sys
from pathlib import Path

import pandas as pd


def get_train_test(target_dir: str) -> tuple[Path, Path]:
    """
    Get the train / test within the target directory.
    The files that should exist are:
    - train_file: <target>/train.csv
    - test_dir: <target>/test/

    :param target_dir: Target directory
    :return: train_file, test_dir
    """
    path = Path(target_dir)
    if path.is_dir():
        train_file = path / "train.csv"
        test_dir = path / "test/"
        if train_file.is_file() and test_dir.is_dir():
            return train_file, test_dir
        sys.exit(
            f"Train file ({train_file}) or test directory ({test_dir}/) not found. Exiting..."
        )
    else:
        sys.exit(f"Train path ({path}) not found. Exiting...")


def get_all_csvs(dir_: Path) -> list[Path]:
    """
    List all csv files in directory

    :param dir_: Directory to read
    :return: List of directories
    """
    # 150_000 samples to predict per test.csv
    return [file for file in dir_.iterdir() if file.is_file() and file.suffix == ".csv"]


def create_submission_csv(to_file: Path, data: pd.DataFrame) -> None:
    """
    Create a kaggle-compatible submission.csv

    :param to_file: Submission file path
    :param data: Submission data
    """
    data.to_csv(to_file, index=False)
    print(f"Submission csv created at {to_file}.")

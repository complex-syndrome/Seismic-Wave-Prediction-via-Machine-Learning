from pathlib import Path

import pandas as pd


def list_all_csvs(dir_: Path) -> list[Path]:
    return list_dir_with_suffix(dir_, ".csv")


def list_models(dir_: Path) -> list[Path]:
    return list_dir_with_suffix(dir_, ".joblib")


def list_dir_with_suffix(dir_: Path, suffix: str) -> list[Path]:
    """
    List all files with .{suffix} in directory

    :param dir_: Directory to read
    :return: List of file paths with .{suffix}
    """
    if suffix[0] != ".":
        suffix = "." + suffix
    return [file for file in dir_.iterdir() if file.is_file() and file.suffix == suffix]


def create_submission_csv(to_file: Path, data: pd.DataFrame) -> None:
    """
    Create a kaggle-compatible submission.csv

    :param to_file: Submission file path
    :param data: Submission data
    """
    data.to_csv(to_file, index=False)
    print(f"Submission csv created at {to_file}.")

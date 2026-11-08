import sys
from pathlib import Path


def get_train_test(target_dir: str) -> tuple[Path, Path]:
    path = Path(target_dir)
    if path.is_dir():
        train_file = path / "train.csv"
        test_dir = path / "test/"
        if train_file.is_file() and test_dir.is_dir():
            return train_file, test_dir
        sys.exit(f"Train file ({train_file}) or test directory ({test_dir}/) not found. Exiting...")
    else:
        sys.exit(f"Train path ({path}) not found. Exiting...")


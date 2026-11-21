from dataclasses import dataclass
from pathlib import Path

import torch

DATA = "assets/"
TRAIN = "train.csv"
TEST = "test/"

_OUT_DIR = "out/"
CACHE = f"{_OUT_DIR}/.cache/"
CHECKPOINTS = f"{_OUT_DIR}/.checkpoints/"
SUBMISSION = f"{_OUT_DIR}/submission/"

TOTAL_ROWS = 629_145_480  # Shape of train.csv df is (629145480, 2)
SEG = 150_000  # Prediction data count, same as test/*.csv
BATCH = 32

# Does not affect output
BLOCK_SIZE = "128MB"  # How fast to insert batches of data, reduce if needed
CHUNK_SIZE = 50_000_000  # Same as above, don't crash your pc

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PARALLEL_MODE = "threads"  # For joblib, check docs for allowed values


@dataclass
class Config:
    """
    The program configuration, hooks with argparse

    Attributes:
        verbose: Enable verbose output
        train_file: File to train on
        test_dir: Folder to test on
        use_cache: Use cached features
    """

    verbose: bool
    train_file: Path
    test_dir: Path
    use_cache: bool


CONFIG = Config(
    verbose=False,
    train_file=Path("."),  # Ignore this: Placeholder
    test_dir=Path("."),  # Ignore this: Placeholder
    use_cache=True,
)

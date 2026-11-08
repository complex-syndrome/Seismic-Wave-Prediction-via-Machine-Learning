from dataclasses import dataclass
from pathlib import Path

DATA = "assets/"
TRAIN = "train.csv"
TEST = "test/"

CACHE = ".cache/"
SUBMISSION = "submission/"

TOTAL_ROWS = 629_145_480 # Shape of train.csv df is (629145480, 2)
BLOCK_SIZE = "128MB" # How fast to insert batches of data, does not affect output, reduce if needed
SEG = 150_000 # Prediction batch, same as test/*.csv

@dataclass
class Config:
    verbose: bool
    train_file: Path
    test_dir: Path
    use_cache: bool

CONFIG = Config(
    verbose = False,
    train_file = Path("."), # Ignore this: Placeholder
    test_dir = Path("."), # Ignore this: Placeholder
    use_cache = True,
)

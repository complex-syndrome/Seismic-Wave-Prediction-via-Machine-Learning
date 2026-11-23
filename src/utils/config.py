import argparse
import sys
from pathlib import Path

from utils.consts import AD, TTF


class Config:
    """
    The program configuration, hooks with argparse
    """

    def __init__(self) -> None:
        # Flags
        self.verbose = False
        self.use_cache = True
        self.window_len = 150_000

        # Inputs
        self.in_dir = Path("assets/")
        self.out_dir = Path("out/")

    def init(self, args) -> None:
        self.set_cfg(args)
        self.sanity_check()
        self.mkdirs()

    @property
    def train_file(self):
        return self.in_dir / "train.csv"

    @property
    def test_dir(self):
        return self.in_dir / "test/"

    # Outputs
    @property
    def raw_dir(self):
        return self.out_dir / ".raw/"

    @property
    def cache_dir(self):
        return self.out_dir / ".cache/"

    @property
    def checkpoints_dir(self):
        return self.out_dir / ".checkpoints/"

    @property
    def plot_dir(self):
        return self.out_dir / "plot/"

    @property
    def submission_dir(self):
        return self.out_dir / "submission/"

    @property
    def ad_cache(self):
        return self.raw_dir / f"{AD}.npy"

    @property
    def ttf_cache(self):
        return self.raw_dir / f"{TTF}.npy"

    def set_cfg(self, args) -> None:
        self.verbose = args.verbose
        self.use_cache = not args.no_cache
        self.window_len = args.window
        self.in_dir = Path(args.train)
        self.out_dir = Path(args.output)

    def mkdirs(self) -> None:
        Path(self.raw_dir).mkdir(parents=True, exist_ok=True)
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        Path(self.checkpoints_dir).mkdir(parents=True, exist_ok=True)
        Path(self.plot_dir).mkdir(parents=True, exist_ok=True)
        Path(self.submission_dir).mkdir(parents=True, exist_ok=True)

    def sanity_check(self) -> None:
        """
        Checks if config values are correct
        """
        if not (self.in_dir.is_dir()):
            sys.exit(
                f"Error: Input folder ({self.in_dir.resolve()}) not found. Exiting..."
            )
        if not (self.train_file.is_file()):
            sys.exit(
                f"Error: Train file ({self.train_file.resolve()}) not found. Exiting..."
            )
        if not self.test_dir.is_dir():
            sys.exit(
                f"Error: Test directory ({self.test_dir.resolve()}/) not found. Exiting..."
            )


CONFIG = Config()


def parse_args(choices: list[str]):
    """
    Parse arguments.
    Check --help to get all flags.

    :param choices: List of models
    """
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "-a",
        "--all",
        help="Run all models [Note: Overrides --model flag]",
        action="store_true",
    )
    ap.add_argument(
        "-v",
        "--verbose",
        help="Enable verbose output",
        action="store_true",
        default=CONFIG.verbose,
    )
    ap.add_argument(
        "-m",
        "--model",
        help="Model to use",
        choices=choices,
        action="extend",
        nargs="+",
    )
    ap.add_argument(
        "-t",
        "--train",
        help="Directory to train on. Searches train.csv and ./test/*.csv",
        default=CONFIG.in_dir,
    )
    ap.add_argument(
        "--no-cache",
        help="Don't use or override existing cache in .cache/, use this flag when data features change",
        action="store_true",
        default=not CONFIG.use_cache,
    )
    ap.add_argument(
        "-o",
        "--output",
        help="Output folder",
        default=CONFIG.out_dir,
    )
    ap.add_argument(
        "-w",
        "--window",
        help="Window length",
        default=CONFIG.window_len,
    )
    return ap.parse_args()

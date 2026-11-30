import argparse
import sys
from enum import Enum, auto
from pathlib import Path

from utils.consts import AD, TTF


class FP(Enum):
    even_more_features = auto()
    solution2ndplace = auto()
    solution1stplace = auto()
    newest = auto()


class PTC(Enum):
    identity = auto()
    sqrt = auto()
    tfrac = auto()
    tmod = auto()


class Config:
    """
    The program configuration, hooks with argparse
    """

    def __init__(self) -> None:
        # Flags
        self.verbose = False
        self.use_cache = True
        self.recache = False
        self.retune_models = False
        self.no_plot = False
        self.no_submit = False

        # Variables
        self.window_len = 150_000
        self.process_ttf = PTC.identity
        self.feature_processing = FP.even_more_features

        # Inputs
        self.in_dir = Path("assets/")
        self.out_dir = Path("out/")
        self.profile_dir = self.profile_autogen()

    def init(self, args) -> None:
        self.set_cfg(args)
        self.sanity_check()
        self.mkdirs()

    @property
    def train_file(self) -> Path:
        return self.in_dir / "train.csv"

    @property
    def test_dir(self) -> Path:
        return self.in_dir / "test/"

    # Outputs
    @property
    def raw_dir(self) -> Path:
        return self.out_dir / ".raw"

    @property
    def tune_dir(self) -> Path:
        return self.out_dir / "tune" / self.profile_dir

    @property
    def cache_dir(self) -> Path:
        return self.out_dir / ".cache" / self.profile_dir

    @property
    def plot_dir(self) -> Path:
        return self.out_dir / "plot" / self.profile_dir

    @property
    def submission_dir(self) -> Path:
        return self.out_dir / "submission" / self.profile_dir

    @property
    def study_storage(self) -> Path:
        return (self.tune_dir / "hyperparams.db").resolve()

    @property
    def ad_cache(self) -> Path:
        return self.raw_dir / f"{AD}.npy"

    @property
    def ttf_cache(self) -> Path:
        return self.raw_dir / f"{TTF}.npy"

    def set_cfg(self, args) -> None:
        self.window_len = args.window

        # Bool
        self.use_cache = not args.no_cache
        self.verbose = args.verbose
        self.no_plot = args.no_plot
        self.no_submit = args.no_submit

        self.recache = args.recache
        self.retune_models = args.retune

        self.process_ttf = PTC[args.process_ttf]
        self.feature_processing = FP[args.feature_processing]

        # Path
        self.profile_dir = args.profile
        self.in_dir = Path(args.train)
        self.out_dir = Path(args.output)

    def mkdirs(self) -> None:
        # Saved to git to reduce submission runtime, can be ignored if needed
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tune_dir.mkdir(parents=True, exist_ok=True)
        self.plot_dir.mkdir(parents=True, exist_ok=True)
        self.submission_dir.mkdir(parents=True, exist_ok=True)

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

    def profile_autogen(self):
        return f"{self.process_ttf}-{self.feature_processing}"


CONFIG = Config()


def parse_args(choices: list[str]):
    """
    Parse arguments.
    Check --help to get all flags.

    :param choices: List of models
    """
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "-m",
        "--model",
        help="Model to use",
        choices=choices,
        action="extend",
        nargs="+",
    )
    ap.add_argument(
        "-p",
        "--profile",
        help="Used to isolate runs, WILL overwrite previous contents for same profile name so please check first",
        default=CONFIG.profile_dir,
    )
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
        "-t",
        "--train",
        help="Directory to train on. Searches train.csv and ./test/*.csv",
        default=CONFIG.in_dir,
    )
    ap.add_argument(
        "--no-cache",
        help="Don't use or override existing cache, use this flag to test data features change",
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
    ap.add_argument(
        "--retune",
        help="Tune / Retune models (If no tuned params found, the program will auto-tune the parameters, this will take some time.)",
        action="store_true",
        default=CONFIG.retune_models,
    )
    ap.add_argument(
        "--recache",
        help="Overwrites all cache.",
        action="store_true",
        default=CONFIG.recache,
    )
    ap.add_argument(
        "--no-plot",
        help="Disables plotting of data",
        action="store_true",
        default=CONFIG.no_plot,
    )
    ap.add_argument(
        "--no-submit",
        help="Disables submitting of data",
        action="store_true",
        default=CONFIG.no_submit,
    )
    ap.add_argument(
        "--process-ttf",
        help="Some processing of ttf you would like to do against",
        default=CONFIG.process_ttf.name,
        choices=[p.name for p in PTC],
    )
    ap.add_argument(
        "--feature-processing",
        help="Some processing of features you would like to do against",
        default=CONFIG.feature_processing.name,
        choices=[p.name for p in FP],
    )
    return ap.parse_args()

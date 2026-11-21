import os
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")


import argparse
import random
import sys
from enum import Enum
from pathlib import Path

import numpy as np
import torch

from models.cnn import CNNModel
from models.lightgbm import LGBMModel
from models.lstm import LSTMModel
from models.random_forest import RFModel
from models.svr import SVRModel
from models.xgboost import XGBoostModel
from utils.consts import CACHE, CHECKPOINTS, CONFIG, DATA, SEED, SUBMISSION
from utils.file_io.io import get_train_test


def init():
    """
    Initialization code
    """
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    Path(CACHE).mkdir(parents=True, exist_ok=True)
    Path(CHECKPOINTS).mkdir(parents=True, exist_ok=True)
    Path(SUBMISSION).mkdir(parents=True, exist_ok=True)


class Models(Enum):
    """
    All models that exists in current program
    argument = (DisplayName, Model)
    """

    svr = ("SVR", SVRModel())
    rf = ("Random Forest", RFModel())
    cnn = ("Convolutional Neural Network", CNNModel())
    lstm = ("Long Short-Term Memory", LSTMModel())
    xgb = ("XGBoost", XGBoostModel())
    lgbm = ("LightGBM", LGBMModel())
    # surprise = ("TODO: A surprise novel model", SurpriseModel())  # TODO: Sth here


def parse_args(choices: list[str]):
    """
    Parse arguments.
    Check --help to get all flags.

    :param choices: List of models
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("-a", "--all", help="Run all models", action="store_true")
    ap.add_argument(
        "-v", "--verbose", help="Enable verbose output", action="store_true"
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
        default=DATA,
    )
    ap.add_argument(
        "--no-cache",
        help="Don't use or override existing cache in .cache/, use this flag when data features change",
        action="store_true",
    )
    return ap.parse_args()


def run(model: Models):
    val = model.value
    s, l = "-", 50

    t = f"\n{s * l} Running model: {val[0]} {s * l}"
    print(t)
    val[1].run()
    print(s * (len(t) - 1))


def main() -> None:
    init()
    choices = [m.name for m in Models]
    args = parse_args(choices)

    print("Initialization Complete.")
    CONFIG.verbose = args.verbose
    CONFIG.use_cache = not args.no_cache
    CONFIG.train_file, CONFIG.test_dir = get_train_test(args.train)

    if args.all:
        for model in Models:
            run(model)
    else:
        if args.model:
            targets = []
            for m in args.model:
                if m not in targets:
                    targets.append(m)

            for target in targets:
                run(Models[target])
        else:
            sys.exit(
                f"No models specified. Quitting... (Use the -m /--model flag and choose from the following [Multiple is allowed]: {choices})"
            )


if __name__ == "__main__":
    main()

# TODO:
# Check optuna:
# - How does it work
# - Compare with self use hyperparams

# NOTE:
# Line graphing CNN is hard???

# Competition year lit review
# Same features or diff features for models

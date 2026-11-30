import os
import warnings

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # Affects CPU only
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"  # must be set before TF initializes
os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
warnings.filterwarnings("ignore")

import optuna
import tensorflow as tf

tf.get_logger().setLevel("ERROR")

from models.cnn import CNNModel
from models.lightgbm import LGBMModel
from models.lstm import LSTMModel
from models.svr import SVRModel
from models.xgboost import XGBoostModel
from utils.config import CONFIG, parse_args
from utils.consts import SEED
from utils.file_io.raw_dataset import write_raw
from utils.log import log_simple

optuna.logging.set_verbosity(optuna.logging.WARNING)

import random
import sys
from enum import Enum

import numpy as np

from models.rf import RFModel


class Models(Enum):
    """
    All models that exists in current program
    argument = (DisplayName, Model)
    """

    rf = ("Random Forest", RFModel)
    svr = ("Support Vector Regression", SVRModel)
    xgb = ("XGBoost", XGBoostModel)
    lgbm = ("LightGBM", LGBMModel)
    cnn = ("Convolutional Neural Network", CNNModel)
    lstm = ("Long Short-Term Memory", LSTMModel)
    # surprise = ("TODO: A surprise novel model", SurpriseModel)  # TODO: Sth here


def global_init():
    """
    Initialization code
    """
    random.seed(SEED)
    np.random.seed(SEED)


def __print_sep(string: str):
    s, l = "-", 50
    t = f"\n{s * l} {string} {s * l}"
    log_simple(t, always_print=True)


def run(model: Models):
    val = model.value
    __print_sep(f"Running model: {val[0]}")
    val[1]().run()


def main() -> None:
    quit()
    global_init()
    args = parse_args([m.name for m in Models])
    CONFIG.init(args)

    __print_sep("Initializing code")

    if args.all:
        CONFIG.profile_dir = CONFIG.profile_autogen()

    log_simple(
        f"Using profile: '{CONFIG.profile_dir}'\n"
        + f"Using process_ttf: '{CONFIG.process_ttf.name}'\n"
        + f"Processing features using: '{CONFIG.feature_processing.name}'\n"
        + "\nInitialization Complete.",
        always_print=True,
    )
    write_raw()

    if args.all:
        for model_path in Models:
            run(model_path)
    else:
        if args.model:
            targets = []
            for model in args.model:
                if model not in targets:
                    targets.append(model)

            for target in targets:
                run(Models[target])
        else:
            sys.exit("No models specified. Quitting... (Check -h/--help for more info)")


if __name__ == "__main__":
    main()

# TODO:
# Check optuna:
# - How does it work
# - Compare with self use hyperparams
# Un-ignore out/ on final submission
# Check metrics

# NOTE:
# Line graphing CNN is hard???

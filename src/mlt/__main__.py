import os
import warnings

from utils.config import CONFIG, parse_args
from utils.consts import SEED
from utils.file_io.raw_dataset import write_raw
from utils.log import log_simple

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # Affects CPU only
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"  # must be set before TF initializes
os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
warnings.filterwarnings("ignore")


import random
import sys
from enum import Enum

import numpy as np
import torch

from models.cnn import CNNModel
from models.lightgbm import LGBMModel
from models.lstm import LSTMModel
from models.random_forest import RFModel
from models.svr import SVRModel
from models.xgboost import XGBoostModel


class Models(Enum):
    """
    All models that exists in current program
    argument = (DisplayName, Model)
    """

    svr = ("Support Vector Regression", SVRModel)
    rf = ("Random Forest", RFModel)
    cnn = ("Convolutional Neural Network", CNNModel)
    lstm = ("Long Short-Term Memory", LSTMModel)
    xgb = ("XGBoost", XGBoostModel)
    lgbm = ("LightGBM", LGBMModel)
    # surprise = ("TODO: A surprise novel model", SurpriseModel)  # TODO: Sth here


def global_init():
    """
    Initialization code
    """
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def run(model: Models, **kwargs):
    val = model.value
    s, l = "-", 50

    t = f"\n{s * l} Running model: {val[0]} {s * l}"
    log_simple(t, verbose=True)
    val[1](**kwargs).run()


def main() -> None:
    global_init()
    args = parse_args([m.name for m in Models])
    CONFIG.init(args)
    log_simple("Initialization Complete.", verbose=True)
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

# NOTE:
# Line graphing CNN is hard???

# Graphs

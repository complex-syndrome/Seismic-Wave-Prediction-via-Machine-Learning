
import argparse
import sys
from enum import Enum

from models.random_forest import RFModel
from models.svr import SVRModel
from utils.consts import CONFIG, DATA
from utils.data_source import get_train_test

# svr__hyperparams = {
#     "svr__C": [0.5, 1, 3, 10, 30],
#     "svr__gamma": ["scale", 0.01, 0.003, 0.001],
#     "svr__epsilon": [0.1, 0.5],
# }

# [C] Regularization (high number less tolerance)
# Gamma (Smoothness of decision boundary, Large will overfit)
# Epsilon (tube penalty width, within tube no penalty)
svr__hyperparams = {
    "svr__C": [3], 
    "svr__gamma": ["scale", 0.01], 
    "svr__epsilon": [0.5], 
}
# Best params: {'svr__C': 3, 'svr__epsilon': 0.5, 'svr__gamma': 0.01}

# BUG: Don't do stupid
rf__hyperparams = {
    "svr__C": [3], 
    "svr__gamma": ["scale", 0.01], 
    "svr__epsilon": [0.5], 
}

class Models(Enum):
    """
    Argparse follows enum name (svr = svr) \
    argument = ("DisplayName", "Model(hyperparams)")
    """
    svr = ("SVR", SVRModel("svr", svr__hyperparams))
    rf = ("Random Forest", RFModel("rf", rf__hyperparams))


def main() -> None:
    choices = [m.name for m in Models]

    ap = argparse.ArgumentParser()
    ap.add_argument("-a", "--all", help="Run all models", action="store_true")
    ap.add_argument("-v", "--verbose", help="Enable verbose mode", action="store_true") # TODO:
    ap.add_argument("-m", "--model", help="Model to use", choices=choices, action="extend", nargs="+") # Allows "-m svr -m rf" or "-m svr rf" to run 2 models at once TODO:
    ap.add_argument("-t", "--train", help="Directory to train on. Searches train.csv and ./test/*.csv", default=DATA)
    ap.add_argument("--no-cache", help="Don't use or override existing cache in .cache/, use this flag when data features change", action="store_true")
    args = ap.parse_args()

    CONFIG.verbose = args.verbose
    CONFIG.use_cache = not args.no_cache
    CONFIG.train_file, CONFIG.test_dir = get_train_test(args.train)
    
    if args.all:
        for model in Models:
            model.value[1].run()
    else:
        if args.model:
            targets = []
            for m in args.model:
                if m not in targets:
                    targets.append(m)

            for target in targets:
                val = Models[target].value
                print(f"Running model: {val[0]}")
                val[1].run()
        else:
            sys.exit(f"No models specified. Quitting... (Use the -m /--model flag and choose from the following: {choices})")
            

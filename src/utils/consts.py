import numpy as np
import torch

AD, TTF = "acoustic_data", "time_to_failure"
D_TYPE = {AD: np.int16, TTF: np.float64}  # Float64 for more precision

TOTAL_ROWS = 629_145_480  # Shape of train.csv df is (629145480, 2)
WINDOW = 150_000  # 150_000 samples to predict per test/_.csv
BATCH = 32
TUNE_TRIALS = 50  # Int | None, check optuna n_trials

# Memory control, does not affect output
BLOCK_SIZE = "128MB"  # How fast to insert batches of data, reduce if needed
CHUNK_SIZE = 50_000_000  # Same as above, don't crash your pc
N_JOBS = -1  # cpu_count() // 2
PARALLEL_MODE = "processes"  # For joblib, check docs for allowed values

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

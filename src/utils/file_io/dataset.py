from pathlib import Path

import dask.dataframe as dd
import numpy as np
from dask.base import compute
from dask.diagnostics.progress import ProgressBar

from utils.consts import BLOCK_SIZE


def read_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Read a csv into np arrays, in parallel

    :param path: CSV path
    :return: acoustic_data, time_to_failure
    """
    # Parallel execution (for me 1m30s => 10s so very fast)
    ddf = dd.read_csv(
        path,
        blocksize=BLOCK_SIZE,
        dtype={"acoustic_data": np.int16, "time_to_failure": np.float64},
    )

    print("Reading through dataset...")
    with ProgressBar():
        return compute(
            ddf["acoustic_data"].to_dask_array(),
            ddf["time_to_failure"].to_dask_array(),
        )

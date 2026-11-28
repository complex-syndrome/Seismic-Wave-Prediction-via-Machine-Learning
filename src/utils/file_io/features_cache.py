from collections.abc import Callable
from pathlib import Path

import joblib

from utils.config import CONFIG
from utils.log import log_simple


def cache_rw(cache_path: Path, data_fn: Callable):
    """
    Attempts to fetch cache if possible, else fallback to data instead

    :param cache_path: The cache file path to read from (if exists)
    :param data_fn: The function that generates the data
    """
    # Load cache if allows
    if CONFIG.use_cache and cache_path.is_file():
        log_simple(f"Using cache into {cache_path.resolve()}\n")
        return joblib.load(cache_path)

    # Calculate new features
    else:
        data = data_fn()
        if (
            CONFIG.use_cache or CONFIG.recache
        ):  # Don't override previous cache if --no-cache, if --recache overwrite the cache value
            log_simple(f"Saving cache into {cache_path.resolve()}\n")
            joblib.dump(data, cache_path)
        return data

import dask.dataframe as dd
import numpy as np
from alive_progress import alive_bar

from utils.config import CONFIG
from utils.consts import AD, BLOCK_SIZE, D_TYPE, TTF
from utils.log import log_simple


def _write_raw() -> None:
    """
    Writes dataset.csv to .npy for disk cache access (less OOM risk)
    """
    # Parallel execution (for me 1m30s => 10s so very fast)
    ddf = dd.read_csv(CONFIG.train_file, blocksize=BLOCK_SIZE, dtype=D_TYPE)

    parts = ddf.to_delayed()
    n = sum(ddf.map_partitions(len).compute())
    ad = np.lib.format.open_memmap(CONFIG.ad_cache, "w+", D_TYPE[AD], (n,))
    ttf = np.lib.format.open_memmap(CONFIG.ttf_cache, "w+", D_TYPE[TTF], (n,))

    idx = 0
    with alive_bar(len(parts), title="Reading raw dataset...") as bar:
        for p in parts:
            df = p.compute()
            l = len(df)

            old = idx
            idx += l

            ad[old:idx] = df[AD].to_numpy()
            ttf[old:idx] = df[TTF].to_numpy()

            bar()

    ad.flush()
    ttf.flush()


def write_raw() -> None:
    if not (CONFIG.ad_cache.is_file() and CONFIG.ttf_cache.is_file()):
        log_simple(
            "Raw data not found. Writing it for faster future loads...",
            always_print=True,
        )
        _write_raw()


def load_raw() -> tuple[np.ndarray, np.ndarray]:
    write_raw()
    return np.load(CONFIG.ad_cache, mmap_mode="r"), np.load(
        CONFIG.ttf_cache, mmap_mode="r"
    )

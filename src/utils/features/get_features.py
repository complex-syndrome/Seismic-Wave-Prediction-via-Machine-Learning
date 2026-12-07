from collections.abc import Callable

from utils.config import CONFIG, FP
from utils.features.ft_v1 import v1
from utils.features.ft_v2 import v2
from utils.features.ft_v3 import v3
from utils.features.ft_v4 import v4


def select_features() -> Callable:
    match CONFIG.feature_processing:
        case FP.v1:
            return v1
        case FP.v2:
            return v2
        case FP.v3:
            return v3
        case FP.v4:
            return v4
        case _:
            raise NotImplementedError(
                f"Fetaure processing function for `{CONFIG.feature_processing.name}` not implemented yet. Check if you already have a cache that can be used instead to run profiles on a python repl instead."
            )

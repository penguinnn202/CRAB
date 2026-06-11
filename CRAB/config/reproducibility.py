import random
from typing import Optional

import numpy as np

from config.default_params import DEFAULT_SEED


def set_global_seed(seed: Optional[int] = None) -> int:
    seed = DEFAULT_SEED if seed is None else int(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed

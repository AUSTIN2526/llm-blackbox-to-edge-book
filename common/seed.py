"""
固定隨機種子。

為什麼每一章都要做這件事？因為模型初始化是隨機的，
你今天跑出 0.87、明天跑出 0.83，會分不清是自己改壞了還是運氣不好。
把種子鎖住，同一份程式每次跑出來的數字就會一樣。
"""
import os
import random

import numpy as np


def set_seed(seed: int = 42, deterministic: bool = False) -> int:
    """把 Python、NumPy、PyTorch 的亂數源全部固定。

    Args:
        seed: 種子值。
        deterministic: 連 cuDNN 的演算法選擇也鎖死。會變慢，但完全可重現。

    Returns:
        實際使用的種子值，方便寫進 log。
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    return seed

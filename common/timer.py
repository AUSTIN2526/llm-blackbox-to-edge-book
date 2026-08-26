"""一個很小的計時器，用來比較「自己寫迴圈」和「交給向量化」差多少。"""
import time


class Timer:
    """用法：

        with Timer("純 Python 迴圈"):
            slow_function()
    """

    def __init__(self, name: str = "", verbose: bool = True):
        self.name = name
        self.verbose = verbose
        self.elapsed = 0.0

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self._t0
        if self.verbose:
            print(f"{self.name:<24} {self.elapsed * 1000:>10.2f} ms")
        return False

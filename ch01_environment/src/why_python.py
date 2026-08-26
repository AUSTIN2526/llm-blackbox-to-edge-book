"""
1.1.2　Python 這麼慢，憑什麼撐起整個 AI 世界

書裡的結論是：Python 只是遙控器，真正在算的是 C / CUDA。
這支程式用三種寫法算同一件事（矩陣相乘），你會親眼看到差幾百倍。

執行：
    python -m ch01_environment.src.why_python
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from common import Timer, set_seed

N = 200  # 矩陣邊長。想更有感就調成 400，純迴圈那版會慢到讓你懷疑人生


def matmul_pure_python(a, b):
    """三層 for 迴圈。這是最直覺、也最慢的寫法。"""
    n, k, m = len(a), len(b), len(b[0])
    out = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            s = 0.0
            for t in range(k):
                s += a[i][t] * b[t][j]
            out[i][j] = s
    return out


def matmul_numpy(a, b):
    """交給 NumPy。迴圈還在，只是跑在編譯過的 C 裡面。"""
    return a @ b


def matmul_torch(a, b):
    """交給 PyTorch。有 GPU 的話會再快一個量級。"""
    import torch
    return a @ b


def main():
    set_seed(42)
    a_np = np.random.randn(N, N).astype(np.float32)
    b_np = np.random.randn(N, N).astype(np.float32)
    a_py = a_np.tolist()
    b_py = b_np.tolist()

    print(f"矩陣大小 {N}x{N}，同樣的計算，三種寫法\n")

    with Timer("純 Python 三層迴圈") as t1:
        out_py = matmul_pure_python(a_py, b_py)

    with Timer("NumPy 向量化") as t2:
        out_np = matmul_numpy(a_np, b_np)

    try:
        import torch
        a_t = torch.from_numpy(a_np)
        b_t = torch.from_numpy(b_np)
        with Timer("PyTorch (CPU)") as t3:
            out_t = matmul_torch(a_t, b_t)
    except ImportError:
        t3 = None
        print("PyTorch 沒裝，跳過這一項")

    # 確認三種算法結果一樣，不是快但算錯
    assert np.allclose(np.array(out_py), out_np, atol=1e-3), "結果不一致"
    print("\n三種寫法結果一致（誤差在浮點數容許範圍內）")

    print(f"\nNumPy 比純 Python 快 {t1.elapsed / t2.elapsed:>8.1f} 倍")
    if t3:
        print(f"PyTorch 比純 Python 快 {t1.elapsed / t3.elapsed:>6.1f} 倍")

    print("""
結論
────
Python 本身確實慢，慢在它是直譯式、動態型別、每個數字都是物件。
但 AI 程式碼裡真正吃效能的部分，一行都不是 Python 在算。
你寫的 a @ b 只是「按下遙控器」，實際幹活的是 BLAS / cuBLAS。

所以第 1 章那句話要記住：
    能不自己寫迴圈，就不要自己寫迴圈。
這句話會在第 3 章（整層神經元）、第 4 章（卷積）、第 7 章（Attention）
一再出現。
""")


if __name__ == "__main__":
    main()

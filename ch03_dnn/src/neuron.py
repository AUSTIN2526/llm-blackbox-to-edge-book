"""
3.1　神經元與神經網路的結構

從書裡那杯手搖飲開始，一路推到整層的矩陣運算。

執行：
    python -m ch03_dnn.src.neuron
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from common import Timer, set_seed


def single_neuron():
    """3.1.1　一顆神經元在做什麼。

    公式 3-1：z = x1*w1 + x2*w2 + x3*w3 + b
    """
    # 1. 定義輸入特徵（Features）
    x1 = 0.7   # 甜度
    x2 = 0.3   # 冰塊量
    x3 = 0.4   # 價格

    # 2. 定義權重（Weights）與偏差（Bias）
    w1 = 0.8   # 甜度的權重較高
    w2 = 0.2   # 冰塊量的權重較低
    w3 = 0.1   # 價格的權重最低
    b = 0.5    # 偏差

    # 3. 神經元的核心計算
    z = (w1 * x1) + (w2 * x2) + (w3 * x3) + b
    # z = 0.56 + 0.06 + 0.04 + 0.5 = 1.16

    print(f"  這杯手搖飲的預測分數為：{z}")
    print("""
  重點不是 1.16 這個數字，而是這個流程：
      輸入乘上權重 -> 全部加總 -> 加上偏差 -> 得到結果

  那 w 是誰決定的？訓練模型就是在找這組 w 和 b。
  模型會先隨便猜，再看自己錯多少，慢慢調。這就是 3.3 和 3.4 要講的。

  為什麼一定要有 b？
      沒有 b，z = wx，只要 x=0 輸出就一定是 0，這條線永遠通過原點。
      w 決定線有多斜，b 決定線在多高的地方。
""")
    return z


def neuron_vectorized():
    """同一件事，用向量寫。這是通往「一整層」的橋。"""
    x = np.array([0.7, 0.3, 0.4])
    w = np.array([0.8, 0.2, 0.1])
    b = 0.5

    z = x @ w + b            # 點積 + 偏差
    print(f"  向量寫法 z = x @ w + b = {z:.2f}（跟上面一樣）")
    return z


def one_layer():
    """3.1.2　把神經元排成一層。

    同一層裡每顆神經元都看到全部輸入，但各有各的 w 和 b。
    """
    x = np.array([0.7, 0.3, 0.4])          # (3,)  三個特徵

    # 4 顆神經元，每顆各有 3 個權重 -> W 形狀 (3, 4)
    W = np.array([
        [0.8, -0.5, 0.2, 0.1],
        [0.2, 0.9, -0.3, 0.4],
        [0.1, 0.3, 0.7, -0.6],
    ])
    b = np.array([0.5, 0.0, -0.2, 0.1])    # (4,)  每顆神經元一個偏差

    z = x @ W + b                          # (4,)  一次算完四顆
    print(f"  輸入 x 形狀 {x.shape}，權重 W 形狀 {W.shape}，輸出 z 形狀 {z.shape}")
    print(f"  z = {np.round(z, 4)}")

    print("""
  形狀怎麼記
      (輸入維度,) @ (輸入維度, 輸出維度) + (輸出維度,) -> (輸出維度,)

  加上批次之後就是你之後每天看到的形狀：
      (batch, in_features) @ (in_features, out_features) -> (batch, out_features)
""")
    return z


def batch_forward():
    """加上批次。這就是 nn.Linear 在做的全部事情。"""
    set_seed(42)
    batch, in_f, out_f = 32, 3, 4

    X = np.random.randn(batch, in_f)
    W = np.random.randn(in_f, out_f) * 0.1
    b = np.zeros(out_f)

    Z = X @ W + b        # 廣播：b 的 (4,) 會自動對齊到 (32, 4)
    print(f"  X {X.shape} @ W {W.shape} + b {b.shape} -> Z {Z.shape}")
    return Z


def loop_vs_matmul():
    """為什麼要寫成矩陣？因為第 1 章那句話。"""
    set_seed(0)
    batch, in_f, out_f = 256, 128, 128
    X = np.random.randn(batch, in_f).astype(np.float32)
    W = np.random.randn(in_f, out_f).astype(np.float32)
    b = np.zeros(out_f, dtype=np.float32)

    def by_loop():
        out = np.zeros((batch, out_f), dtype=np.float32)
        for i in range(batch):
            for j in range(out_f):
                out[i, j] = np.dot(X[i], W[:, j]) + b[j]
        return out

    with Timer("一顆一顆算") as t1:
        a = by_loop()
    with Timer("整層一次算") as t2:
        c = X @ W + b

    assert np.allclose(a, c, atol=1e-3)
    print(f"  結果一樣，但快了 {t1.elapsed / t2.elapsed:.0f} 倍")
    print("  第 1 章那句話：能不自己寫迴圈，就不要自己寫迴圈。")


def main():
    for title, fn in [
        ("3.1.1 一顆神經元", single_neuron),
        ("3.1.1 向量寫法", neuron_vectorized),
        ("3.1.2 排成一層", one_layer),
        ("3.1.2 加上批次", batch_forward),
        ("為什麼要用矩陣", loop_vs_matmul),
    ]:
        print(f"\n{'─' * 4} {title} {'─' * 40}")
        fn()


if __name__ == "__main__":
    main()

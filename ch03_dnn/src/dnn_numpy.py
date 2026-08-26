"""
3.5.1　從零蓋一個 DNN（純 NumPy，不用任何框架）

這支程式把前面所有東西組起來：
    神經元 -> 層 -> 激活 -> 損失 -> 反向傳播 -> 梯度下降

每一行你都看得懂，沒有任何魔法。

執行：
    python -m ch03_dnn.src.dnn_numpy
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from common import set_seed


class Linear:
    """全連接層。對應 PyTorch 的 nn.Linear。"""

    def __init__(self, in_features, out_features, rng):
        # He 初始化：配 ReLU 用的。乘上 sqrt(2/in) 讓每層輸出的變異數維持穩定
        self.W = rng.standard_normal((in_features, out_features)) * np.sqrt(2.0 / in_features)
        self.b = np.zeros(out_features)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.x = None

    def forward(self, x):
        self.x = x                  # 存起來，反向傳播要用
        return x @ self.W + self.b

    def backward(self, grad):
        # 三條公式，就是 3.4 手算的那三條
        self.dW = self.x.T @ grad
        self.db = grad.sum(axis=0)
        return grad @ self.W.T      # 傳給前一層

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class ReLU:
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad):
        return grad * self.mask     # 正的原樣過，負的直接切斷

    def params(self):
        return []


class SoftmaxCrossEntropy:
    """把 Softmax 和 CrossEntropy 綁在一起。

    綁在一起的理由在 losses.py 講過：導數會漂亮地化簡成 (probs - onehot)。
    """

    def __init__(self):
        self.probs = None
        self.labels = None

    def forward(self, logits, labels):
        shifted = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(shifted)
        self.probs = e / e.sum(axis=1, keepdims=True)
        self.labels = labels
        n = logits.shape[0]
        return float(-np.log(self.probs[np.arange(n), labels] + 1e-12).mean())

    def backward(self):
        n = self.probs.shape[0]
        grad = self.probs.copy()
        grad[np.arange(n), self.labels] -= 1.0
        return grad / n


class MLP:
    """把層串起來。對應 PyTorch 的 nn.Sequential。"""

    def __init__(self, sizes, seed=42):
        rng = np.random.default_rng(seed)
        self.layers = []
        for i in range(len(sizes) - 1):
            self.layers.append(Linear(sizes[i], sizes[i + 1], rng))
            if i < len(sizes) - 2:            # 最後一層不接激活
                self.layers.append(ReLU())
        self.criterion = SoftmaxCrossEntropy()

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
            
        return x

    def backward(self):
        grad = self.criterion.backward()
        for layer in reversed(self.layers):    # 注意 reversed，反向就是倒著走
            grad = layer.backward(grad)

    def step(self, lr):
        """梯度下降。就是 w = w - lr * grad。"""
        for layer in self.layers:
            for p, g in layer.params():
                p -= lr * g                    # 就地更新

    def n_params(self):
        return sum(p.size for layer in self.layers for p, _ in layer.params())


def make_spiral(n_per_class=200, n_class=3, seed=0):
    """做一個螺旋資料集。

    為什麼用螺旋？因為它「線性不可分」——
    你畫不出直線把三類分開，模型一定要靠激活函數學會轉彎才做得到。
    這正好驗證了 3.2.1 的重點。
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n_per_class * n_class, 2))
    y = np.zeros(n_per_class * n_class, dtype=int)
    for c in range(n_class):
        idx = range(n_per_class * c, n_per_class * (c + 1))
        r = np.linspace(0.0, 1.0, n_per_class)
        t = np.linspace(c * 4, (c + 1) * 4, n_per_class) + rng.standard_normal(n_per_class) * 0.2
        X[idx] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[idx] = c
    return X, y


def train(epochs=1000, lr=0.5, hidden=64, verbose=True):
    set_seed(42)
    X, y = make_spiral()
    model = MLP([2, hidden, hidden, 3])

    if verbose:
        print(f"  資料 {X.shape}，三分類，螺旋狀（線性不可分）")
        print(f"  模型 2 -> {hidden} -> {hidden} -> 3，共 {model.n_params():,} 個參數\n")
        print(f"  {'epoch':<8}{'loss':<12}{'accuracy':<10}")

    history = []
    for epoch in range(epochs + 1):
        logits = model.forward(X)                 # 前向
        loss = model.criterion.forward(logits, y) # 算錯多少
        model.backward()                          # 反向，把梯度算出來
        model.step(lr)                            # 更新參數

        acc = (logits.argmax(axis=1) == y).mean()
        history.append((loss, acc))
        if verbose and epoch % 200 == 0:
            print(f"  {epoch:<8}{loss:<12.4f}{acc:<10.2%}")

    if verbose:
        print(f"""
  從 33%（亂猜）train 到 {history[-1][1]:.1%}。
  整段程式沒有用到任何深度學習框架，全部是 NumPy。

  對照一下你剛剛寫了什麼：
      model.forward(X)              -> 第 3.1 節的 x @ W + b，堆了三層
      criterion.forward(logits, y)  -> 第 3.3 節的 CrossEntropy
      model.backward()              -> 第 3.4 節的鏈鎖法則
      model.step(lr)                -> 第 3.3.2 節的 w = w - lr * grad

  下一節用 PyTorch 改寫，你會發現這四行變成四行，但意義完全一樣。
""")
    return model, history


if __name__ == "__main__":
    train()

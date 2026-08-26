"""
3.3.1　損失函數，告訴模型你錯多少

執行：
    python -m ch03_dnn.src.losses
"""
import numpy as np

from .activations import softmax


def mse(pred, target):
    """均方誤差。回歸任務用，例如預測房價、預測分數。"""
    return float(np.mean((pred - target) ** 2))


def mse_grad(pred, target):
    """dL/dpred = 2(pred - target) / N"""
    return 2.0 * (pred - target) / pred.size


def binary_cross_entropy(prob, target, eps=1e-12):
    """二分類。prob 是 sigmoid 之後的機率。"""
    prob = np.clip(prob, eps, 1 - eps)     # 防止 log(0) 變成 -inf
    return float(-np.mean(target * np.log(prob) + (1 - target) * np.log(1 - prob)))


def cross_entropy(logits, labels, eps=1e-12):
    """多分類。注意輸入是 logits（還沒 softmax 的原始輸出）。

    為什麼框架的 CrossEntropyLoss 要吃 logits 不吃機率？
    因為 log(softmax(x)) 可以合併化簡，數值上穩定太多。
    你自己先 softmax 再取 log，遇到極小機率就會爆炸。
    """
    probs = softmax(logits, axis=-1)
    n = logits.shape[0]
    picked = probs[np.arange(n), labels]
    return float(-np.mean(np.log(np.clip(picked, eps, None))))


def cross_entropy_grad(logits, labels):
    """這是整個深度學習最漂亮的一條梯度。

        dL/dlogits = softmax(logits) - onehot(labels)

    Softmax 和 CrossEntropy 的導數在推導時大量抵消，
    最後只剩「預測機率減掉正確答案」這麼簡單的一行。
    也因為這樣，框架才會把兩者綁在一起叫 CrossEntropyLoss。
    """
    n = logits.shape[0]
    grad = softmax(logits, axis=-1)
    grad[np.arange(n), labels] -= 1.0
    return grad / n


def demo():
    print("── MSE（回歸） " + "─" * 40)
    pred = np.array([2.5, 0.0, 2.0])
    target = np.array([3.0, -0.5, 2.0])
    print(f"  預測 {pred}  答案 {target}")
    print(f"  MSE  = {mse(pred, target):.4f}")
    print(f"  梯度 = {np.round(mse_grad(pred, target), 4)}")

    print("\n── CrossEntropy（分類） " + "─" * 33)
    logits = np.array([[2.0, 1.0, 0.1],
                       [0.5, 2.5, 0.3]])
    labels = np.array([0, 1])              # 兩筆的正確答案

    probs = softmax(logits, axis=-1)
    print(f"  logits\n{np.round(logits, 3)}")
    print(f"  softmax 之後\n{np.round(probs, 4)}")
    print(f"  正確答案 {labels}")
    print(f"  loss = {cross_entropy(logits, labels):.4f}")
    print(f"  梯度 = softmax - onehot\n{np.round(cross_entropy_grad(logits, labels), 4)}")

    print("""
  手算驗證第一筆
    logits = [2.0, 1.0, 0.1]
    exp    = [7.389, 2.718, 1.105]，總和 11.212
    softmax= [0.659, 0.242, 0.099]        <- 書裡出現過這組數字
    正確答案是第 0 類，機率 0.659
    loss   = -log(0.659) = 0.4170

  梯度就是 [0.659-1, 0.242, 0.099] = [-0.341, 0.242, 0.099]，再除以 batch。
  負的那一項代表「這個要往上推」，正的代表「往下壓」。
""")

    print("── 為什麼分類不用 MSE " + "─" * 34)
    print("""
  1. 梯度形狀不好。用 MSE 配 sigmoid 時，預測錯得越離譜梯度反而越小，
     模型會卡在錯誤答案上動不了。CrossEntropy 錯越多梯度越大，很合理。
  2. 機率解釋。CrossEntropy 直接對應最大概似估計，數學上站得住腳。
  3. 實務上就是收斂比較快。這件事第 3 章記住結論就好。
""")


if __name__ == "__main__":
    demo()

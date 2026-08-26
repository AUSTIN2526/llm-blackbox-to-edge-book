"""
3.2.1　激活函數，讓模型學會轉彎

每個函數都寫兩個版本：本體 f(x)，以及它的導數 f'(x)。
導數是 3.4 反向傳播要用的，先在這裡準備好。

執行：
    python -m ch03_dnn.src.activations
"""
import numpy as np


# ─────────────────────────────────────────────────────────
# Sigmoid：把任何數字壓到 (0, 1)
# ─────────────────────────────────────────────────────────
def sigmoid(x):
    # 直接寫 1/(1+exp(-x)) 在 x 很負的時候 exp 會爆掉，這裡做數值穩定處理
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def sigmoid_grad(x):
    """導數 = s(1-s)。注意最大值只有 0.25，這就是梯度消失的元凶。"""
    s = sigmoid(x)
    return s * (1 - s)


# ─────────────────────────────────────────────────────────
# Tanh：壓到 (-1, 1)，第 5 章 RNN 用的就是它
# ─────────────────────────────────────────────────────────
def tanh(x):
    return np.tanh(x)


def tanh_grad(x):
    return 1.0 - np.tanh(x) ** 2


# ─────────────────────────────────────────────────────────
# ReLU：負的變 0，正的原樣輸出。現代網路的預設選擇
# ─────────────────────────────────────────────────────────
def relu(x):
    return np.maximum(0.0, x)


def relu_grad(x):
    """x>0 導數是 1，x<0 是 0。x=0 不可微，實務上就當作 0。

    導數是 1 這件事非常關鍵：梯度往回傳時完全不會被縮小，
    這就是 ReLU 能撐起深層網路的原因。
    """
    return (x > 0).astype(x.dtype)


def leaky_relu(x, alpha=0.01):
    """負的部分留一點斜率，避免神經元「死掉」。"""
    return np.where(x > 0, x, alpha * x)


def leaky_relu_grad(x, alpha=0.01):
    return np.where(x > 0, 1.0, alpha)


# ─────────────────────────────────────────────────────────
# GELU：Transformer 的標準配備（第 7 章 FFN 用它）
# ─────────────────────────────────────────────────────────
def gelu(x):
    """tanh 近似版本，跟原始論文和多數框架的實作一致。"""
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x ** 3)))


def gelu_grad(x):
    c = np.sqrt(2.0 / np.pi)
    inner = c * (x + 0.044715 * x ** 3)
    t = np.tanh(inner)
    dinner = c * (1 + 3 * 0.044715 * x ** 2)
    return 0.5 * (1 + t) + 0.5 * x * (1 - t ** 2) * dinner


# ─────────────────────────────────────────────────────────
# Softmax：多分類的最後一關，把一排數字變成機率
# ─────────────────────────────────────────────────────────
def softmax(x, axis=-1):
    """一定要先減最大值，否則 exp 會 overflow。這是最經典的數值穩定技巧。"""
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_grad),
    "tanh": (tanh, tanh_grad),
    "relu": (relu, relu_grad),
    "leaky_relu": (leaky_relu, leaky_relu_grad),
    "gelu": (gelu, gelu_grad),
}


def check_gradients():
    """用數值微分驗證我們寫的導數是對的。

    數值微分：f'(x) ≈ (f(x+h) - f(x-h)) / 2h
    這招在你自己實作任何梯度時都該用一次，第 12 章手刻 LoRA 也可以這樣驗。
    """
    # 刻意避開 x=0。ReLU 和 LeakyReLU 在原點不可微，
    # 數值微分會給出左右導數的平均（0.5），那不是實作錯誤。
    x = np.linspace(-3, 3, 41) + 0.037
    h = 1e-5
    print(f"  {'函數':<12}{'解析導數 vs 數值導數的最大誤差':<20}")
    for name, (f, g) in ACTIVATIONS.items():
        numeric = (f(x + h) - f(x - h)) / (2 * h)
        err = np.max(np.abs(g(x) - numeric))
        status = "通過" if err < 1e-5 else "有問題"
        print(f"  {name:<12}{err:.2e}   {status}")

    print("""
  小提醒：這裡刻意避開了 x=0。
  ReLU 在原點不可微，數值微分會給出左右導數的平均 0.5，
  但我們的實作回傳 0。這不是 bug，是那個點本來就沒有導數，
  實務上就直接當作 0 處理。""")


def why_relu_wins():
    print("""
  為什麼現代網路幾乎都用 ReLU 系列？

  看 sigmoid 的導數：s(1-s)，最大值出現在 x=0，只有 0.25。
  一個 10 層的網路，梯度往回傳要連乘 10 次，
      0.25^10 ≈ 0.00000095
  梯度到最前面幾層時已經幾乎歸零，那幾層等於沒在學。
  這就是「梯度消失」，也是 2010 年之前深度網路訓不起來的主因。

  ReLU 的導數在 x>0 時是 1，連乘一百次還是 1。
  梯度可以原封不動地傳回去，所以才堆得起 50 層、100 層。

  第 5 章的 LSTM、第 7 章的殘差連接，解決的是同一個問題：
      讓梯度有一條不被連乘吃掉的路。
""")


def main():
    x = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    print(f"  輸入 x = {x}\n")
    for name, (f, _) in ACTIVATIONS.items():
        print(f"  {name:<12}{np.round(f(x), 4)}")
    print(f"\n  softmax     {np.round(softmax(x), 4)}  總和={softmax(x).sum():.1f}")

    print(f"\n{'─' * 4} 梯度驗證 {'─' * 40}")
    check_gradients()

    print(f"\n{'─' * 4} 為什麼 ReLU 贏 {'─' * 36}")
    why_relu_wins()


if __name__ == "__main__":
    main()

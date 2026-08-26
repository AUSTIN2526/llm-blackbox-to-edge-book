"""
4.3　卷積的四個參數與池化

Kernel Size、Stride、Padding、Channel，以及輸出尺寸公式。

執行：
    python -m ch04_cnn.src.conv_params
"""
import numpy as np


def output_size(in_size, kernel, stride=1, padding=0, dilation=1):
    """4.3.2　輸出尺寸公式。

        out = floor((in + 2*padding - dilation*(kernel-1) - 1) / stride) + 1

    這條公式你之後會用一輩子。形狀對不上的時候，先算這個。
    """
    return (in_size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


def explain_params():
    print("""
  四個參數在幹嘛
  ──────────────
  kernel_size  一次看多大的範圍。影像常用 3x3，文字常用 2/3/4/5
  stride       一次滑幾格。1 是最細，2 會讓輸出尺寸直接砍半
  padding      邊緣補幾圈 0。目的是讓輸出尺寸不要一直縮，也讓邊緣不被忽略
  channels     輸入/輸出有幾張特徵圖。輸出通道數 = 你要學幾種花紋
""")

    print(f"  {'情境':<28}{'in':<6}{'k':<4}{'s':<4}{'p':<4}{'out':<6}")
    print("  " + "─" * 54)
    cases = [
        ("最基本", 32, 3, 1, 0),
        ("padding=1 保持尺寸", 32, 3, 1, 1),
        ("stride=2 尺寸砍半", 32, 3, 2, 1),
        ("5x5 kernel", 32, 5, 1, 2),
        ("文字 seq=128, k=3", 128, 3, 1, 0),
        ("文字 seq=128, k=5", 128, 5, 1, 0),
    ]
    for name, i, k, s, p in cases:
        print(f"  {name:<28}{i:<6}{k:<4}{s:<4}{p:<4}{output_size(i, k, s, p):<6}")

    print("""
  兩個很實用的記法
  ────────────────
  想讓輸出尺寸跟輸入一樣（same padding）：
      padding = (kernel_size - 1) // 2      且 stride=1
      所以 k=3 配 p=1、k=5 配 p=2、k=7 配 p=3

  想讓尺寸剛好砍半：
      stride=2, kernel=3, padding=1
""")


def param_count():
    """算參數量。這件事第 12 章算 LoRA 省多少的時候會再用一次。"""
    print("  卷積層的參數量 = kernel_h * kernel_w * in_channels * out_channels + out_channels")
    print()
    print(f"  {'層':<32}{'參數量':<14}{'說明'}")
    print("  " + "─" * 70)

    cases = [
        ("Conv2d(3, 64, k=3)", 3 * 3 * 3 * 64 + 64, "影像第一層"),
        ("Conv2d(64, 128, k=3)", 3 * 3 * 64 * 128 + 128, "影像第二層"),
        ("Conv1d(300, 100, k=3)", 3 * 300 * 100 + 100, "TextCNN 一種 kernel"),
        ("Linear(224*224*3, 1000)", 224 * 224 * 3 * 1000 + 1000, "全連接處理影像"),
    ]
    for name, n, note in cases:
        print(f"  {name:<32}{n:<14,}{note}")

    print("""
  看最後兩行的對比。同樣是處理輸入，全連接層的參數量是 1.5 億，
  卷積層只有幾萬。這就是 4.1.1 說的全連接層第一個問題：參數量爆炸。

  4.1.2 的兩個解法
    局部連接  每個神經元只看一小塊，不看全部
    權重共享  同一個卷積核在整張圖上重複使用，所以參數量跟圖多大無關
""")


def pooling_demo():
    """4.3.3　池化，把重點留下來就好。"""
    x = np.array([
        [1, 3, 2, 4],
        [5, 6, 1, 2],
        [7, 2, 8, 3],
        [1, 4, 2, 9],
    ], dtype=float)

    def max_pool(a, size=2):
        h, w = a.shape
        return np.array([[a[i:i + size, j:j + size].max()
                          for j in range(0, w, size)]
                         for i in range(0, h, size)])

    def avg_pool(a, size=2):
        h, w = a.shape
        return np.array([[a[i:i + size, j:j + size].mean()
                          for j in range(0, w, size)]
                         for i in range(0, h, size)])

    print("  輸入 (4x4)\n", x)
    print("\n  MaxPool 2x2 —— 每個 2x2 區塊只留最大值\n", max_pool(x))
    print("\n  AvgPool 2x2 —— 每個 2x2 區塊取平均\n", avg_pool(x))

    print("""
  池化在做三件事
    1. 尺寸變小 -> 後面的層算得更快、參數更少
    2. 抓重點   -> MaxPool 保留最強的訊號
    3. 位移不變 -> 特徵稍微移動一點，池化後的結果還是一樣

  文字上最常用的是 Global Max Pooling（整條序列取一個最大值）。
  意思是：不管這個 n-gram 出現在句子的第幾個位置，只要它出現過，
  這個特徵就被抓到。這對情感分類非常合理——
  「難吃」出現在句首還句尾，都一樣是負評。
""")


def main():
    print(f"\n{'─' * 4} 4.3.1 四個參數 {'─' * 40}")
    explain_params()
    print(f"\n{'─' * 4} 4.1 為什麼不用全連接 {'─' * 34}")
    param_count()
    print(f"\n{'─' * 4} 4.3.3 池化 {'─' * 44}")
    pooling_demo()


if __name__ == "__main__":
    main()

"""
4.2　卷積到底在做什麼

用純 NumPy 手刻，數字跟書上 4.2.1 那個 4x4 的例子完全一樣。

執行：
    python -m ch04_cnn.src.conv_numpy
"""
import numpy as np


def conv2d_naive(x, k):
    """最直覺的寫法，就是書裡那段推導式。

    x[i:i+3, j:j+3] 切出一個小區塊
    * k              對應位置相乘
    .sum()           全部加起來
    """
    kh, kw = k.shape
    oh, ow = x.shape[0] - kh + 1, x.shape[1] - kw + 1
    return np.array([
        [(x[i:i + kh, j:j + kw] * k).sum() for j in range(ow)]
        for i in range(oh)
    ])


def book_example():
    """4.2.1　書上的例子，答案應該是 [[4, 6], [4, 7]]。"""
    x = np.array([
        [1, 2, 0, 1],
        [0, 1, 3, 2],
        [2, 1, 0, 1],
        [1, 0, 2, 3],
    ])

    k = np.array([
        [1, 0, 1],
        [0, 1, 0],
        [1, 0, 1],
    ])

    out = conv2d_naive(x, k)
    print("  輸入 x (4x4)\n", x)
    print("\n  卷積核 k (3x3)\n", k)
    print("\n  輸出 out (2x2)\n", out)
    print("\n  跟書上一致：", np.array_equal(out, np.array([[4, 6], [4, 7]])))

    # 逐格拆解，讓你看到每個數字怎麼來的
    print("\n  逐格拆解（第一格 out[0,0]）：")
    patch = x[0:3, 0:3]
    print("    切出來的小區塊\n", patch)
    print("    對應相乘\n", patch * k)
    print(f"    加總 = {(patch * k).sum()}")

    print("""
  那兩個看起來很嚇人的 Σ，說穿了就是在描述這個動作：
      每個位置乘一下，全部加起來，再把小方塊移到下一個位置繼續算。

  卷積核裡的數字是誰決定的？讓模型自己學的。
  它們跟第 3 章的 w 完全一樣，一樣會被 loss.backward() 算梯度、
  被 optimizer.step() 更新。
""")
    return out


def what_kernels_learn():
    """訓練之後的卷積核長什麼樣？用幾個經典的手工核示範。"""
    # 一張簡單的圖：左半黑、右半白
    img = np.zeros((8, 8))
    img[:, 4:] = 1.0

    kernels = {
        "垂直邊緣偵測": np.array([[-1, 0, 1],
                                  [-1, 0, 1],
                                  [-1, 0, 1]]),
        "水平邊緣偵測": np.array([[-1, -1, -1],
                                  [0, 0, 0],
                                  [1, 1, 1]]),
        "模糊（平均）": np.ones((3, 3)) / 9.0,
        "銳化": np.array([[0, -1, 0],
                          [-1, 5, -1],
                          [0, -1, 0]]),
    }

    print("  輸入影像（左半 0、右半 1，中間有一條垂直邊）\n")
    print(np.array2string(img, precision=0))

    for name, k in kernels.items():
        out = conv2d_naive(img, k)
        print(f"\n  {name}")
        print(np.array2string(np.round(out, 2), precision=2))

    print("""
  看垂直邊緣偵測那組：中間那一行數字特別大，正好落在黑白交界處。
  卷積核就是這樣「偵測某種花紋」的。

  真實模型不會用手工核，它會自己從資料學出來。
  訓練幾輪之後，第一層通常會自己長出類似上面這些邊緣偵測器。
""")


def conv1d_demo():
    """4.4　從 2D 影像翻譯到 1D 文字。

    文字是一維的序列，所以卷積核只往一個方向滑。
    """
    # 假設一句話有 6 個字，每個字用 4 維向量表示
    # 注意形狀慣例：(seq_len, embed_dim)
    seq = np.arange(24, dtype=float).reshape(6, 4)

    # Conv1d 的卷積核形狀是 (kernel_size, embed_dim)
    # 關鍵：kernel 的第二維一定等於 embed_dim，一次吃掉整個詞向量
    k = np.ones((3, 4))

    out = np.array([(seq[i:i + 3] * k).sum() for i in range(len(seq) - 3 + 1)])

    print(f"  序列形狀 {seq.shape}  (6 個字，每字 4 維)")
    print(f"  卷積核　 {k.shape}  (一次看 3 個字，吃掉完整的 4 維)")
    print(f"  輸出　　 {out.shape}  ->", out)

    print("""
  兩個關鍵差異
  ────────────
  1. 文字的卷積核**只往一個方向滑**（沿著句子），不像影像要上下左右滑。
     因為把詞向量的第 1 維和第 2 維切開來看，是沒有意義的。

  2. 卷積核的寬度**一定等於 embedding 維度**。
     所以 kernel_size=3 的意思是「一次看 3 個字」，
     這就是為什麼說：卷積核就是 n-gram 偵測器。

  kernel_size=2 -> 抓 bigram，像「不錯」「很棒」
  kernel_size=3 -> 抓 trigram，像「不好吃」「有夠讚」
  kernel_size=4 -> 抓四字詞，像「物超所值」

  TextCNN 的做法就是同時開好幾種 kernel_size，一次抓不同長度的詞組。
""")


def main():
    for title, fn in [("4.2.1 書上的例子", book_example),
                      ("卷積核在偵測什麼", what_kernels_learn),
                      ("4.4 翻譯到 1D 文字", conv1d_demo)]:
        print(f"\n{'─' * 4} {title} {'─' * 40}")
        fn()


if __name__ == "__main__":
    main()

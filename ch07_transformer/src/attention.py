"""
7.2　Self-Attention 完整拆解

公式 7-1：
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

跟第 6 章一模一樣，差別只在於 Q、K、V 全部來自同一句話。

執行：
    python -m ch07_transformer.src.attention
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """公式 7-1 的直接實作。整個 Transformer 就靠這五行。

    q, k, v: (..., seq_len, d_k)
    mask:    (..., seq_len, seq_len)  True/1 代表可以看，False/0 代表遮住
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)     # (..., n, n)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    weights = F.softmax(scores, dim=-1)                    # 注意是最後一維
    if dropout is not None:
        weights = dropout(weights)

    return weights @ v, weights


class SelfAttention(nn.Module):
    """7.2.1　Q、K、V 從哪裡來。

    答案：同一個輸入 x，分別乘上三個不同的權重矩陣。

        Q = x W_q     我想找什麼
        K = x W_k     我能提供什麼
        V = x W_v     我實際的內容

    ★ 為什麼要三個不同的矩陣？直接用 x 自己跟自己算不行嗎？
      不行。如果 Q = K = x，那 scores = x·x，對角線（自己跟自己）
      永遠是最大的，每個詞只會關注自己，整層等於什麼都沒做。
      分成三個矩陣，模型才能學到「A 這種角色的詞，應該去找 B 這種角色的詞」。
    """

    def __init__(self, d_model, dropout=0.1, bias=True):
        super().__init__()
        self.d_model = d_model
        self.W_q = nn.Linear(d_model, d_model, bias=bias)
        self.W_k = nn.Linear(d_model, d_model, bias=bias)
        self.W_v = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        q, k, v = self.W_q(x), self.W_k(x), self.W_v(x)
        return scaled_dot_product_attention(q, k, v, mask, self.dropout)


def formula_breakdown():
    """7.2.2　那條公式，逐項拆開。"""
    print("""
  Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

  第一項  QK^T          算所有詞之間的相似度
          Q 的形狀是 (n, d)，K^T 是 (d, n)，相乘得到 (n, n)。
          這個 n×n 的矩陣就是注意力分數矩陣，
          第 i 列第 j 行代表「第 i 個詞對第 j 個詞的關注程度」。
          一句 10 個字的話，就產生一張 10×10 的表。
          ★ 這張表也是 O(n²) 這個代價的來源。

  第二項  / sqrt(d_k)   縮放。下一小節專門講為什麼。

  第三項  softmax       在每一列上做，讓每個詞分配出去的注意力加起來等於 1。
          ★ 注意是對最後一個維度做，寫程式時是 dim=-1，寫錯就整個壞掉。

  第四項  乘上 V        用權重去混合 V，得到每個位置的新表示，形狀回到 (n, d)。
""")


def manual_calculation():
    """7.2.4　手算一次。數字跟書上完全一樣。"""
    print("""
  設定：三個詞，每個詞用 2 維向量表示（真實模型是 512 或 4096 維，
        這裡縮到 2 維才手算得動）。為了方便，假設 W_q = W_k = W_v = I，
        也就是 Q = K = V = X。
""")
    X = torch.tensor([[1.0, 0.0],     # 詞 1
                      [0.0, 1.0],     # 詞 2
                      [1.0, 0.0]])    # 詞 3，跟詞 1 一樣
    Q = K = V = X
    d_k = 2

    print(f"  X = Q = K = V =\n{X.numpy()}\n")

    print("  第一步，算 QK^T")
    scores = Q @ K.T
    print(f"{scores.numpy()}")
    print("    對角線是自己跟自己（都是 1），")
    print("    [0,2] 和 [2,0] 也是 1，因為詞 1 和詞 3 完全一樣\n")

    print(f"  第二步，除以 sqrt(d_k) = sqrt(2) ≈ {math.sqrt(2):.3f}")
    scaled = scores / math.sqrt(d_k)
    print(f"{scaled.numpy().round(3)}")
    print(f"    詞 1 那一列變成 [{scaled[0,0]:.3f}, {scaled[0,1]:.3f}, {scaled[0,2]:.3f}]\n")

    print("  第三步，對每一列做 Softmax")
    print(f"    三個分數取指數：e^{scaled[0,0]:.3f}={math.exp(scaled[0,0]):.3f}、"
          f"e^0=1、e^{scaled[0,2]:.3f}={math.exp(scaled[0,2]):.3f}")
    total = math.exp(scaled[0, 0]) + 1 + math.exp(scaled[0, 2])
    print(f"    總和 {total:.3f}")
    weights = F.softmax(scaled, dim=-1)
    print(f"    所以權重是 {[round(x, 3) for x in weights[0].tolist()]}")
    print(f"{weights.numpy().round(3)}\n")

    print("  第四步，乘上 V")
    out = weights @ V
    print(f"{out.numpy().round(4)}")

    print(f"""
  解讀
  ────
  詞 1 的新表示是 {[round(x, 3) for x in out[0].tolist()]}。
  它把 {weights[0,0]:.1%} 的注意力給自己、{weights[0,1]:.1%} 給詞 2、
  {weights[0,2]:.1%} 給詞 3。

  因為詞 3 跟詞 1 內容一樣，所以它們互相關注的程度也一樣高。
  這就是 Self-Attention 在做的事：**每個詞都去看整句話，
  然後根據相似度，把別人的資訊混一點到自己身上**。

  ★ 對照第 6 章：那時候 Q 來自 Decoder、K/V 來自 Encoder（Cross-Attention）。
    現在 Q、K、V 全部來自同一句話，所以叫 Self-Attention。公式完全沒變。
""")
    return out, weights


def why_sqrt_dk():
    """7.2.3　為什麼要除以根號 d。"""
    print("""
  假設 q 和 k 的每一維都是獨立、平均 0、變異數 1 的隨機變數，
  那麼 q·k 這個點積的變異數就是 d_k。

  維度越高，點積的數值範圍就越大。
""")
    torch.manual_seed(0)
    print(f"  {'d_k':<10}{'點積的標準差':<20}{'Softmax 之後最大權重':<24}{'狀況'}")
    print("  " + "─" * 74)

    for d in [4, 16, 64, 256, 1024]:
        q = torch.randn(2000, d)
        k = torch.randn(2000, d)
        dots = (q * k).sum(-1)

        # 模擬一列 8 個候選的 softmax
        sample_scores = torch.randn(8) * dots.std()
        w_no_scale = F.softmax(sample_scores, dim=-1).max()
        status = "正常" if w_no_scale < 0.9 else "接近 one-hot，梯度快消失"
        print(f"  {d:<10}{dots.std():<20.3f}{w_no_scale:<24.4f}{status}")

    print("""
  問題在哪
  ────────
  Softmax 的特性是：輸入的數值差距越大，輸出就越接近 one-hot。
  一旦變成 one-hot（某一格接近 1，其他接近 0），
  Softmax 的梯度就會趨近於 0 —— 這一層就學不動了。

  除以 sqrt(d_k) 之後，點積的變異數被拉回 1，
  不管 d_k 是 64 還是 4096，數值範圍都差不多，Softmax 就不會飽和。

  ★ 這是一個「一個常數救了整個架構」的經典例子。
    論文裡只用了一句話帶過，但拿掉它，深層 Transformer 根本訓不起來。
""")


def demo_shapes():
    """實際跑一次，確認形狀。"""
    torch.manual_seed(0)
    d_model, seq_len, batch = 64, 10, 2
    attn = SelfAttention(d_model)
    x = torch.randn(batch, seq_len, d_model)

    out, w = attn(x)
    print(f"  輸入 x        {tuple(x.shape)}")
    print(f"  輸出          {tuple(out.shape)}   <- 跟輸入一樣，這很重要")
    print(f"  注意力權重    {tuple(w.shape)}   <- 那個 n×n 的表")
    print(f"  每列加總      {w[0, 0].sum():.4f}  (Softmax 保證是 1)")

    print("""
  ★ 輸出形狀跟輸入一樣，這件事很關鍵。
    因為形狀不變，所以可以一層一層無限堆疊下去。
    GPT-3 堆了 96 層，就是靠這個性質。
""")


def main():
    print("─" * 4 + " 7.2.2 公式逐項拆開 " + "─" * 40)
    formula_breakdown()
    print("─" * 4 + " 7.2.4 手算一次 " + "─" * 44)
    manual_calculation()
    print("─" * 4 + " 7.2.3 為什麼除以根號 d " + "─" * 36)
    why_sqrt_dk()
    print("─" * 4 + " 形狀確認 " + "─" * 50)
    demo_shapes()


if __name__ == "__main__":
    main()

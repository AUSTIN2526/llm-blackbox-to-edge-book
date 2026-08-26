"""
6.3 ~ 6.4　資訊瓶頸、Attention 登場、Q/K/V

這一節是整本書的轉捩點。看懂了，第 7 章的 Transformer 就只是把它放大。

執行：
    python -m ch06_seq2seq_attention.src.attention
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────
# 6.4.3　三種對齊分數的算法
# ─────────────────────────────────────────────────────────
class DotProductAttention(nn.Module):
    """最單純：直接做點積。要求 Q 和 K 維度一樣。

        score = q · k

    第 7 章 Transformer 用的就是這個（再加上縮放）。
    """

    def forward(self, query, keys, values, mask=None):
        """
        query:  (B, H)      Decoder 這一步的狀態
        keys:   (B, S, H)   Encoder 每個位置的輸出
        values: (B, S, H)   通常跟 keys 是同一個東西
        mask:   (B, S)      1 是真的、0 是 padding
        """
        scores = torch.bmm(keys, query.unsqueeze(2)).squeeze(2)    # (B, S)
        return self._finish(scores, values, mask)

    @staticmethod
    def _finish(scores, values, mask):
        if mask is not None:
            # padding 的位置給 -inf，softmax 之後就變成 0
            scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)                        # (B, S)
        context = torch.bmm(weights.unsqueeze(1), values).squeeze(1)  # (B, H)
        return context, weights


class ScaledDotProductAttention(DotProductAttention):
    """加上縮放。第 7.2.3 會專門講為什麼要除以根號 d。"""

    def forward(self, query, keys, values, mask=None):
        d = query.size(-1)
        scores = torch.bmm(keys, query.unsqueeze(2)).squeeze(2) / math.sqrt(d)
        return self._finish(scores, values, mask)


class BahdanauAttention(nn.Module):
    """加性注意力（2014 年原始論文的做法）。

        score = v^T · tanh(W_q q + W_k k)

    多了一個小網路，表達力稍強，但慢很多。
    後來大家都改用點積，因為點積可以直接用矩陣乘法批次算完。
    """

    def __init__(self, hidden_size, attn_size=None):
        super().__init__()
        attn_size = attn_size or hidden_size
        self.Wq = nn.Linear(hidden_size, attn_size, bias=False)
        self.Wk = nn.Linear(hidden_size, attn_size, bias=False)
        self.v = nn.Linear(attn_size, 1, bias=False)

    def forward(self, query, keys, values, mask=None):
        q = self.Wq(query).unsqueeze(1)          # (B, 1, A)
        k = self.Wk(keys)                        # (B, S, A)
        scores = self.v(torch.tanh(q + k)).squeeze(2)   # (B, S)
        return DotProductAttention._finish(scores, values, mask)


class LuongGeneralAttention(nn.Module):
    """乘性注意力：score = q^T W k。點積和加性的折衷。"""

    def __init__(self, hidden_size):
        super().__init__()
        self.W = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, query, keys, values, mask=None):
        scores = torch.bmm(self.W(keys), query.unsqueeze(2)).squeeze(2)
        return DotProductAttention._finish(scores, values, mask)


# ─────────────────────────────────────────────────────────
# 手算示範
# ─────────────────────────────────────────────────────────
def manual_attention():
    """6.4.4　用最小的數字手算一次，你會發現它一點都不複雜。"""
    print("""
  設定：Decoder 現在要生成第一個字，它的狀態是 q。
        Encoder 讀完「我 愛 你」，留下三個向量 k1, k2, k3。
""")
    q = torch.tensor([1.0, 0.0])
    K = torch.tensor([[1.0, 0.0],      # k1，跟 q 方向一樣
                      [0.0, 1.0],      # k2，跟 q 垂直
                      [0.7, 0.7]])     # k3，介於中間
    V = torch.tensor([[10.0, 0.0],     # v1
                      [0.0, 10.0],     # v2
                      [5.0, 5.0]])     # v3

    print(f"  q  = {q.tolist()}")
    print(f"  K  =\n{K.numpy()}")
    print(f"  V  =\n{V.numpy()}\n")

    print("  第一步，用點積算分數（q 跟每個 k 有多像）")
    scores = K @ q
    for i, s in enumerate(scores.tolist(), 1):
        print(f"    score{i} = q · k{i} = {s:.3f}")

    print("\n  第二步，Softmax 正規化成權重（加起來等於 1）")
    w = F.softmax(scores, dim=-1)
    print(f"    weights = {[round(x, 4) for x in w.tolist()]}   總和 {w.sum():.1f}")

    print("\n  第三步，用權重去加權平均 V")
    context = w @ V
    print(f"    context = {[round(x, 4) for x in context.tolist()]}")

    print(f"""
  解讀
  ────
  q 跟 k1 方向完全一樣，所以 k1 拿到最高的權重（{w[0]:.1%}）。
  k2 跟 q 垂直，點積是 0，權重最低（{w[1]:.1%}）。

  結果 context 明顯偏向 v1，也就是「Decoder 這一步主要在看第一個詞」。

  這就是 Attention 的全部。三步：
      算分數 -> Softmax -> 加權平均
""")


def dictionary_analogy():
    print("""
  6.4.1　查字典的比喻

    Query (Q)  你想查的東西        「我現在要翻譯的這個位置，需要什麼資訊？」
    Key   (K)  字典裡的每個詞條    「原文每個位置分別代表什麼」
    Value (V)  詞條對應的解釋      「原文每個位置實際的內容」

    差別在於，一般的字典是精確比對——查「蘋果」就只給你「蘋果」那一條。
    Attention 是模糊比對——它算出「你的問題跟每一條有多像」，
    然後把所有解釋按照相似度加權平均起來。

  6.4.2　在 Seq2Seq 裡誰是誰

    Q = Decoder 這一步的隱藏狀態
    K = Encoder 每個位置的輸出
    V = Encoder 每個位置的輸出（跟 K 一樣）

    ★ 這叫 Cross-Attention：Q 來自一邊，K/V 來自另一邊。
      第 7 章的 Decoder Block 裡有一模一樣的東西。

    到了第 7 章的 Self-Attention，K、Q、V 全部來自同一句話，
    只是各自乘上不同的權重矩陣。公式一個字都沒變。
""")


def information_bottleneck_demo():
    """6.3.1　用實驗證明資訊瓶頸真的存在。"""
    print("""
  6.3.1　瓶頸，一個向量裝不下一整句話

  沒有 Attention 的 Seq2Seq，不管原句多長，都要壓成同一個大小的向量。
  一句 5 個字可以，50 個字呢？500 個字呢？

  這就像要你看完一整本書之後，只准用一句話轉述給別人，
  然後那個人要靠這句話重寫整本書。
""")
    print(f"  {'原句長度':<14}{'context 維度':<16}{'每個字分到多少維'}")
    print("  " + "─" * 50)
    for L in [5, 10, 30, 100, 500]:
        print(f"  {L:<14}{256:<16}{256 / L:>12.2f}")

    print("""
  維度是固定的，句子越長，每個字能分到的資訊越少。
  實驗上也看得到：沒有 Attention 的 Seq2Seq，翻譯品質在
  原句超過大約 30 個詞之後就會急速下降。

  6.3.2　Attention 登場

  解法很直覺：**不要只給一個向量，把每個位置的表示全部留著**。
  Decoder 每生成一個字，就回頭去看一次原文，
  自己決定這一步要重點看哪幾個位置。

  這就是「讓模型學會回頭看」。
""")


def compare_variants():
    """三種算分數的方法，跑一次比較。"""
    torch.manual_seed(0)
    B, S, H = 2, 5, 32
    query = torch.randn(B, H)
    keys = torch.randn(B, S, H)
    values = torch.randn(B, S, H)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])   # 第二句只有 3 個真 token

    print(f"  {'方法':<26}{'額外參數':<14}{'第二句的權重（後兩格應為 0）'}")
    print("  " + "─" * 72)
    for name, attn in [
        ("Dot Product", DotProductAttention()),
        ("Scaled Dot Product", ScaledDotProductAttention()),
        ("Bahdanau (加性)", BahdanauAttention(H)),
        ("Luong General (乘性)", LuongGeneralAttention(H)),
    ]:
        ctx, w = attn(query, keys, values, mask)
        n = sum(p.numel() for p in attn.parameters())
        print(f"  {name:<26}{n:<14,}{[round(x, 3) for x in w[1].tolist()]}")

    print("""
  注意 mask 的效果：第二句後兩格的權重是 0.0，
  代表 padding 完全沒有被關注到。

  masked_fill(mask == 0, -inf) 這一招，第 7 章的 Causal Mask 和
  Padding Mask 用的是完全一樣的手法。
""")


def main():
    print("─" * 4 + " 6.3.1 資訊瓶頸 " + "─" * 44)
    information_bottleneck_demo()
    print("─" * 4 + " 6.4.1~6.4.2 查字典的比喻 " + "─" * 34)
    dictionary_analogy()
    print("─" * 4 + " 6.4.4 手算一次 " + "─" * 44)
    manual_attention()
    print("─" * 4 + " 6.4.3 三種算分數的方法 " + "─" * 36)
    compare_variants()


if __name__ == "__main__":
    main()

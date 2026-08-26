"""
7.4　位置編碼，拿掉 RNN 之後的副作用

7.4.1　一個很嚴重的漏洞
    Self-Attention 是「集合運算」，它根本不知道順序。
    把句子裡的字打亂重排，算出來的結果一模一樣（只是跟著換位置）。

    「我 打 他」和「他 打 我」對 Self-Attention 來說完全等價。

執行：
    python -m ch07_transformer.src.positional
"""
import math

import torch
import torch.nn as nn


def prove_permutation_invariance():
    """證明 Self-Attention 真的不知道順序。"""
    from .attention import SelfAttention

    torch.manual_seed(0)
    attn = SelfAttention(8, dropout=0.0).eval()

    x = torch.randn(1, 4, 8)
    perm = torch.tensor([2, 0, 3, 1])

    with torch.no_grad():
        out1 = attn(x)[0][0]              # 原順序
        out2 = attn(x[:, perm])[0][0]     # 打亂後

    print(f"  原順序的輸出（第 {perm[0].item()} 個位置）  "
          f"{out1[perm[0]].numpy().round(4)[:4]} ...")
    print(f"  打亂後的輸出（第 0 個位置）      "
          f"{out2[0].numpy().round(4)[:4]} ...")
    print(f"  最大差距 {(out1[perm] - out2).abs().max():.2e}")
    print("""
  完全一樣。打亂輸入的順序，輸出只是跟著換位置，內容一個字都沒變。

  這代表 Self-Attention 對「我打他」和「他打我」的理解是相同的。
  RNN 沒有這個問題，因為它本來就是一步一步走的。
  我們拿掉 RNN 換來了平行運算，代價就是要自己把順序資訊補回去。
""")


class SinusoidalPositionalEncoding(nn.Module):
    """7.4.2　正弦位置編碼（原始論文的做法）。

    公式 7-2、7-3：
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    為什麼用 sin/cos 這種奇怪的東西？三個理由：
      1. 不用學，直接算，不佔參數
      2. 值域固定在 [-1, 1]，不會蓋過原本的詞向量
      3. 可以外推到訓練時沒見過的長度（理論上）

    不同維度對應不同頻率：低維變化快（管相鄰位置），
    高維變化慢（管長距離），像時鐘的秒針和時針。
    """

    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1).float()
        # 用 exp(log(...)) 的寫法是為了數值穩定，直接算次方在 d_model 大時會爆
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # register_buffer：跟著模型走（存檔、搬到 GPU），但不是參數、不訓練
        # 第 8 章 8.4.2 你會看到 GPT-2 的 causal mask 也是用 buffer 存的
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class LearnedPositionalEncoding(nn.Module):
    """7.4.3　學習式位置編碼。BERT 和 GPT-2 用的就是這種。

    做法更暴力：直接開一個 nn.Embedding，讓模型自己學。

    優點：簡單，效果通常也不差
    缺點：★ 沒辦法超過訓練時設定的最大長度，因為那個位置根本沒有對應的向量。
          這就是為什麼 BERT 的輸入被死死限制在 512 個 token。
    """

    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.max_len = max_len

    def forward(self, x):
        n = x.size(1)
        if n > self.max_len:
            raise ValueError(f"序列長度 {n} 超過上限 {self.max_len}。"
                             "這就是學習式位置編碼的死穴。")
        pos = torch.arange(n, device=x.device)
        return self.dropout(x + self.pos_emb(pos))


# ─────────────────────────────────────────────────────────
# 7.4.4　RoPE，現在的主流
# ─────────────────────────────────────────────────────────
def build_rope_cache(seq_len, head_dim, base=10000.0, device=None):
    """預先算好 cos / sin 表。"""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)                 # (seq_len, head_dim/2)
    emb = torch.cat([freqs, freqs], dim=-1)          # (seq_len, head_dim)
    return emb.cos(), emb.sin()


def rotate_half(x):
    """把後半段搬到前面並取負號。這是旋轉矩陣的高效實作。"""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin):
    """把 RoPE 套到 Q 和 K 上。

    ★ 注意：RoPE 不加在輸入上，而是在算 Attention 之前，
      直接對 Q 和 K 做旋轉。V 完全不動。

    q, k: (B, h, n, d_k)
    cos, sin: (n, d_k)
    """
    cos = cos.unsqueeze(0).unsqueeze(0)     # (1, 1, n, d_k)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_out = q * cos + rotate_half(q) * sin
    k_out = k * cos + rotate_half(k) * sin
    return q_out, k_out


def explain_rope():
    print("""
  7.4.4　現在的主流，RoPE

  前面兩種都是把位置資訊「加」到輸入上，但這有兩個問題：
    1. 資訊經過很多層之後會被稀釋
    2. 模型真正需要的常常是**相對位置**（這兩個詞差幾格），不是絕對位置

  RoPE（旋轉位置編碼）換了個思路：
  ★ 不加在輸入上，而是在算 Attention 的時候，把 Q 和 K 按照位置旋轉一個角度。

  概念是這樣的：
    把向量的每兩個維度看成平面上的一個點，
    然後根據它在句子裡的位置，把這個點旋轉對應的角度。
    位置 1 轉 θ、位置 2 轉 2θ、位置 3 轉 3θ。

  ★ 神奇的地方在於，兩個向量做點積時，結果只跟它們的**角度差**有關。
    位置 5 和位置 3 的角度差是 2θ
    位置 105 和位置 103 的角度差也是 2θ

    所以模型算出來的相關性，天然就只跟相對距離有關。

  這就是為什麼 RoPE 在長文本上表現特別好，
  也是 LLaMA、Qwen、Mistral 等現代 LLM 幾乎全部改用它的原因。
  第 10 章 10.2.3 會再深入講一次，還有長度外推的 YaRN、NTK 那些技巧。
""")


def verify_rope_relative():
    """驗證 RoPE 真的只跟相對位置有關。"""
    torch.manual_seed(0)
    head_dim, seq_len = 16, 200
    cos, sin = build_rope_cache(seq_len, head_dim)

    q = torch.randn(1, 1, 1, head_dim)
    k = torch.randn(1, 1, 1, head_dim)

    print(f"  {'q 位置':<10}{'k 位置':<10}{'相對距離':<12}{'旋轉後的點積'}")
    print("  " + "─" * 52)

    for pq, pk in [(3, 1), (5, 3), (105, 103), (7, 2), (52, 47), (152, 147)]:
        qr = q * cos[pq] + rotate_half(q) * sin[pq]
        kr = k * cos[pk] + rotate_half(k) * sin[pk]
        dot = (qr * kr).sum().item()
        print(f"  {pq:<10}{pk:<10}{pq - pk:<12}{dot:.6f}")

    print("""
  相對距離一樣的組合，點積完全相同（位置 3-1、5-3、105-103 都是距離 2）。
  絕對位置從 3 跳到 105，結果一點都沒變。

  ★ 這就是 RoPE 的核心性質：只認相對距離，不認絕對位置。
""")


def compare_encodings():
    """三種位置編碼的比較。"""
    print(f"  {'方法':<22}{'參數量':<14}{'能否外推':<14}{'誰在用'}")
    print("  " + "─" * 68)
    rows = [
        ("正弦（Sinusoidal）", "0", "理論上可以", "原始 Transformer"),
        ("學習式（Learned）", "max_len × d", "不行", "BERT、GPT-2"),
        ("RoPE", "0", "可以，還能延展", "LLaMA、Qwen、Mistral"),
        ("ALiBi", "0", "很好", "BLOOM、MPT"),
    ]
    for r in rows:
        print(f"  {r[0]:<22}{r[1]:<14}{r[2]:<14}{r[3]}")

    print("""
  小提示
  ──────
  位置編碼是目前還在快速演進的領域，你會看到 ALiBi、NoPE、YaRN 等各種變體，
  大多都是為了解決「訓練時 4K、推論時想要 128K」這個長度外推問題。

  但不管哪一種，要解決的問題永遠是同一個：
      ★ Self-Attention 本身不知道順序，我們得想辦法告訴它。

  抓住這句話，你看任何新的位置編碼論文都不會迷路。
""")


def main():
    print("─" * 4 + " 7.4.1 證明 Attention 不知道順序 " + "─" * 26)
    prove_permutation_invariance()
    print("─" * 4 + " 7.4.4 RoPE " + "─" * 48)
    explain_rope()
    print("─" * 4 + " 驗證 RoPE 只認相對位置 " + "─" * 36)
    verify_rope_relative()
    print("─" * 4 + " 三種位置編碼比較 " + "─" * 42)
    compare_encodings()


if __name__ == "__main__":
    main()

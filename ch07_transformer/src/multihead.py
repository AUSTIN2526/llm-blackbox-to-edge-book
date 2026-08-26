"""
7.3　Multi-Head Attention，一顆頭不夠用

★ 最重要的觀念：多頭不是「變胖」，是「切開」。
  d_model=512、8 個頭，不是變成 8×512，而是每個頭分到 64 維。
  總參數量跟單頭完全一樣。

執行：
    python -m ch07_transformer.src.multihead
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    """
    形狀變化（7.3.3）：

        x           (B, n, d_model)
        after W_q   (B, n, d_model)
        view        (B, n, h, d_k)          d_k = d_model // h
        transpose   (B, h, n, d_k)          <- 把頭這一維提到前面，才能平行算
        attention   (B, h, n, d_k)
        transpose   (B, n, h, d_k)
        reshape     (B, n, d_model)         <- 拼回去
        after W_o   (B, n, d_model)
    """

    def __init__(self, d_model, num_heads, dropout=0.1, bias=True):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model({d_model}) 必須能被 num_heads({num_heads}) 整除")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model, bias=bias)
        self.W_k = nn.Linear(d_model, d_model, bias=bias)
        self.W_v = nn.Linear(d_model, d_model, bias=bias)
        self.W_o = nn.Linear(d_model, d_model, bias=bias)     # 別忘了輸出投影
        self.dropout = nn.Dropout(dropout)

    def _split(self, x):
        """(B, n, d_model) -> (B, h, n, d_k)"""
        B, n, _ = x.shape
        return x.view(B, n, self.num_heads, self.d_k).transpose(1, 2)

    def _merge(self, x):
        """(B, h, n, d_k) -> (B, n, d_model)

        ★ contiguous() 不能省。transpose 之後記憶體不連續，
          直接 view 會報錯：view size is not compatible with input tensor's size and stride
        """
        B, h, n, d_k = x.shape
        return x.transpose(1, 2).contiguous().view(B, n, h * d_k)

    def forward(self, query, key=None, value=None, mask=None, return_weights=False):
        """
        key/value 不給就用 query（Self-Attention）。
        給了就是 Cross-Attention（第 6 章那個，也是 Decoder 第二層在做的事）。
        """
        key = query if key is None else key
        value = query if value is None else value

        q = self._split(self.W_q(query))
        k = self._split(self.W_k(key))
        v = self._split(self.W_v(value))

        if mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(1)          # (B, 1, n, n) 廣播到所有頭

        out, weights = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        out = self.W_o(self._merge(out))

        return (out, weights) if return_weights else out


def why_multihead():
    print("""
  7.3.1　為什麼要多頭

  一句話裡，詞跟詞之間的關係不只一種。

      「那隻在公園裡追著球跑的狗很開心」

    語法關係：「狗」是「跑」的主詞
    修飾關係：「在公園裡」修飾「跑」
    指代關係：「那隻」指向「狗」
    情感關係：「開心」形容「狗」

  一組 Q/K/V 只能學到一種關注模式。
  多頭就是同時開好幾組，各自學各自的關係，最後拼起來。

  實驗上確實看得到分工：有的頭專門看相鄰的詞、
  有的專門看句法上的依存關係、有的專門盯著句號和特殊符號。
  第 8 章 8.2.2 會帶你打開真的 BERT 來看這件事。

  7.3.2　多頭不是變胖，是切開

  ★ 這是最多人誤會的地方。

    d_model = 512，8 個頭
    -> 每個頭只分到 512 / 8 = 64 維
    -> 總參數量跟單頭一模一樣

  所以多頭是**免費的**。同樣的參數量，換來八種不同的關注視角。
  這大概是整個 Transformer 裡投資報酬率最高的設計。
""")


def shape_walkthrough():
    """7.3.3　形狀怎麼變，一步一步印出來。"""
    torch.manual_seed(0)
    B, n, d_model, h = 2, 6, 64, 8
    mha = MultiHeadAttention(d_model, h)
    x = torch.randn(B, n, d_model)

    print(f"  設定：batch={B}, seq_len={n}, d_model={d_model}, heads={h}, d_k={d_model//h}\n")
    print(f"  {'步驟':<36}{'形狀'}")
    print("  " + "─" * 58)
    print(f"  {'輸入 x':<36}{tuple(x.shape)}")

    q = mha.W_q(x)
    print(f"  {'W_q(x)':<36}{tuple(q.shape)}")

    q_view = q.view(B, n, h, mha.d_k)
    print(f"  {'view(B, n, h, d_k)':<36}{tuple(q_view.shape)}")

    q_t = q_view.transpose(1, 2)
    print(f"  {'transpose(1, 2)  <- 頭提到前面':<36}{tuple(q_t.shape)}")

    k_t = mha._split(mha.W_k(x))
    scores = q_t @ k_t.transpose(-2, -1) / math.sqrt(mha.d_k)
    print(f"  {'QK^T / sqrt(d_k)':<36}{tuple(scores.shape)}   <- 每個頭一張 n×n 表")

    v_t = mha._split(mha.W_v(x))
    ctx = F.softmax(scores, -1) @ v_t
    print(f"  {'weights @ V':<36}{tuple(ctx.shape)}")

    merged = mha._merge(ctx)
    print(f"  {'transpose + contiguous + view':<36}{tuple(merged.shape)}")

    out = mha.W_o(merged)
    print(f"  {'W_o(...)':<36}{tuple(out.shape)}   <- 回到跟輸入一樣")

    print("""
  兩個最常見的錯誤
  ────────────────
  1. 忘記 contiguous()
     RuntimeError: view size is not compatible with input tensor's size and stride
     transpose 之後記憶體不連續，要先 contiguous() 才能 view

  2. 忘記 W_o
     很多人以為拼回去就結束了。但 W_o 很重要——
     沒有它，各個頭的輸出只是被硬接在一起，沒有機會互相交流。
""")


def param_check():
    """驗證「多頭不是變胖」。"""
    d_model = 512
    print(f"  d_model = {d_model}\n")
    print(f"  {'頭數':<10}{'每頭維度':<14}{'總參數量':<16}{'跟單頭比'}")
    print("  " + "─" * 52)

    base = None
    for h in [1, 2, 4, 8, 16]:
        mha = MultiHeadAttention(d_model, h)
        n = sum(p.numel() for p in mha.parameters())
        base = base or n
        print(f"  {h:<10}{d_model // h:<14}{n:<16,}{n / base:.4f}x")

    print("""
  完全一樣。多頭是免費的午餐。
""")


def main():
    print("─" * 4 + " 7.3.1~7.3.2 為什麼要多頭 " + "─" * 34)
    why_multihead()
    print("─" * 4 + " 7.3.3 形狀怎麼變 " + "─" * 42)
    shape_walkthrough()
    print("─" * 4 + " 參數量驗證 " + "─" * 48)
    param_check()


if __name__ == "__main__":
    main()

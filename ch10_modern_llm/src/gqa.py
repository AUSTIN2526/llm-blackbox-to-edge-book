"""
10.3　注意力機制的省錢改良，GQA

執行：
    python -m ch10_modern_llm.src.gqa
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import RotaryEmbedding, apply_rotary


class GroupedQueryAttention(nn.Module):
    """
    三種模式（用 num_kv_heads 控制）：

      MHA  num_kv_heads == num_heads     每個 Q 頭有自己的 K/V   （第 7 章）
      GQA  1 < num_kv_heads < num_heads  幾個 Q 頭共用一組 K/V   （LLaMA-2 70B）
      MQA  num_kv_heads == 1             全部 Q 頭共用一組 K/V   （PaLM）

    ★ 為什麼要這樣做？
      因為 KV Cache 太吃記憶體（第 8.4.4 算過那筆帳）。
      一個 70B 模型、8K 上下文，光 KV Cache 就要 20 GB。

      GQA 讓 8 個 Q 頭共用一組 K/V，記憶體直接砍到八分之一。
      效果幾乎沒有損失。

    ★ 為什麼砍 K/V 而不砍 Q？
      因為只有 K 和 V 需要被 cache（Q 每一步都是新的）。
      砍 Q 會直接減少模型的表達能力，砍 K/V 影響小很多。
    """

    def __init__(self, dim, num_heads, num_kv_heads=None, max_seq_len=2048,
                 rope_base=10000.0):
        super().__init__()
        num_kv_heads = num_kv_heads or num_heads
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads 必須能被 num_kv_heads 整除")

        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.n_rep = num_heads // num_kv_heads      # 每組 K/V 被幾個 Q 頭共用
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)   # 變小了
        self.v_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)   # 變小了
        self.o_proj = nn.Linear(num_heads * self.head_dim, dim, bias=False)

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len, rope_base)

    @staticmethod
    def repeat_kv(x, n_rep):
        """把每組 K/V 複製 n_rep 份，配對到對應的 Q 頭。

        ★ 注意這只是為了計算方便才展開，
          真正存進 KV Cache 的是展開「之前」的版本，那才是省記憶體的關鍵。
        """
        if n_rep == 1:
            return x
        B, n_kv, n, d = x.shape
        return (x[:, :, None, :, :]
                .expand(B, n_kv, n_rep, n, d)
                .reshape(B, n_kv * n_rep, n, d))

    def forward(self, x, mask=None, past_kv=None, use_cache=False):
        B, n, _ = x.shape

        q = self.q_proj(x).view(B, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, n, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, n, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE：套在 Q 和 K 上，V 不動
        offset = past_kv[0].size(2) if past_kv is not None else 0
        cos, sin = self.rope(offset + n, x.device)
        q, k = apply_rotary(q, k, cos[offset:offset + n], sin[offset:offset + n])

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present = (k, v) if use_cache else None      # ★ 存的是展開前的版本

        # 展開之後才做注意力計算
        k_rep = self.repeat_kv(k, self.n_rep)
        v_rep = self.repeat_kv(v, self.n_rep)

        scores = q @ k_rep.transpose(-2, -1) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        out = scores.softmax(-1) @ v_rep

        out = out.transpose(1, 2).contiguous().view(B, n, -1)
        return self.o_proj(out), present


def compare_three():
    """MHA / GQA / MQA 的參數量和 KV Cache 比較。"""
    dim, heads = 4096, 32
    print(f"  d_model={dim}, num_heads={heads}\n")
    print(f"  {'模式':<26}{'kv_heads':<12}{'參數量':<18}{'KV Cache 相對大小'}")
    print("  " + "─" * 72)

    base_kv = None
    for label, n_kv in [("MHA（第 7 章）", 32), ("GQA-8（LLaMA-2 70B）", 8),
                        ("GQA-4", 4), ("MQA（PaLM）", 1)]:
        attn = GroupedQueryAttention(dim, heads, n_kv)
        n_params = sum(p.numel() for p in attn.parameters()
                       if p.requires_grad and p.dim() > 1)
        kv_size = n_kv
        base_kv = base_kv or kv_size
        print(f"  {label:<26}{n_kv:<12}{n_params:<18,}{kv_size/base_kv:>8.3f}x")

    print("""
  ★ GQA-8 把 KV Cache 砍到四分之一，MQA 砍到三十二分之一。

    參數量也順便變小了（因為 k_proj 和 v_proj 的輸出維度變小）。
""")


def real_memory():
    """實際算 KV Cache 省多少 GB。"""
    print(f"  {'模型':<30}{'層':<6}{'Q 頭':<8}{'KV 頭':<8}{'8K KV Cache'}")
    print("  " + "─" * 70)

    configs = [
        ("LLaMA-1-65B (MHA)", 80, 64, 64, 128),
        ("LLaMA-2-70B (GQA-8)", 80, 64, 8, 128),
        ("LLaMA-3-8B (GQA-4)", 32, 32, 8, 128),
        ("Mistral-7B (GQA-4)", 32, 32, 8, 128),
        ("Qwen2-7B (GQA)", 28, 28, 4, 128),
    ]
    for name, L, qh, kvh, dk in configs:
        seq, bsz, bytes_per = 8192, 1, 2
        size = 2 * L * kvh * dk * seq * bsz * bytes_per
        print(f"  {name:<30}{L:<6}{qh:<8}{kvh:<8}{size/1e9:>8.2f} GB")

    print("""
  ★ LLaMA-1-65B 用 MHA，8K 上下文的 KV Cache 要 21 GB。
    LLaMA-2-70B 改用 GQA-8，同樣的條件只要 2.7 GB。

    模型更大，但 KV Cache 小了八倍。這就是 GQA 的價值。

  ★ 為什麼這件事這麼重要？
    因為推論服務要同時處理很多請求（batch）。
    KV Cache 小八倍，代表同一張卡可以服務八倍的使用者。
    這直接對應到營運成本。
""")


def quality_note():
    print("""
  效果會不會變差？

  論文的結論是：
    MQA（全部共用一組）  效果有明顯損失
    GQA（分成幾組）      效果幾乎跟 MHA 一樣

  直覺上的解釋：
    完全共用等於強迫所有頭看同一份「索引」和「內容」，
    多頭的多樣性就沒了（第 7.3.1 講過多頭的意義）。
    分成 8 組還保有相當的多樣性，但記憶體已經省了大半。

  ★ 一個實用的轉換技巧
    論文也提出可以把已經訓練好的 MHA 模型「轉換」成 GQA：
    把要共用的那幾組 K/V 權重取平均，然後用少量資料繼續訓練一下。
    這樣不用從零重訓就能享受 GQA 的好處。
""")


def main():
    print("─" * 4 + " 三種模式比較 " + "─" * 46)
    compare_three()
    print("─" * 4 + " 真實模型的 KV Cache " + "─" * 40)
    real_memory()
    print("─" * 4 + " 效果會不會變差 " + "─" * 44)
    quality_note()


if __name__ == "__main__":
    main()

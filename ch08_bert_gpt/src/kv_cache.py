"""
8.4.4　KV Cache 在程式裡長什麼樣

第 7 章講 KV Cache 是理論，這裡是實作，就三行。

執行：
    python -m ch08_bert_gpt.src.kv_cache
"""
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def why_cache():
    print("""
  問題在哪
  ────────
  自迴歸生成的時候，每產生一個新 token，我們就把「整個已生成的序列」
  重新丟進模型算一次。

    第 1 步：算 [我]                     -> 1 個 token 的 K、V
    第 2 步：算 [我, 愛]                 -> 2 個
    第 3 步：算 [我, 愛, 寫]             -> 3 個
    ...
    第 n 步：算 [我, 愛, 寫, ..., 式]    -> n 個

  但是！前面那些 token 的 K 和 V，每一步算出來都是一模一樣的
  （因為它們的輸入沒變，而且有 causal mask，它們也看不到後面）。

  ★ 所以我們把算過的 K、V 存起來，下一步只算新的那一個。
    這就是 KV Cache。

  複雜度從 O(n²) 降到 O(n)。
""")


class CachedAttention(nn.Module):
    """帶 KV Cache 的單頭 Attention。核心就是那三行 torch.cat。"""

    def __init__(self, d_model, num_heads=4):
        super().__init__()
        self.h = num_heads
        self.dk = d_model // num_heads
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out = nn.Linear(d_model, d_model)

    def _split(self, x):
        B, n, _ = x.shape
        return x.view(B, n, self.h, self.dk).transpose(1, 2)

    def forward(self, x, past_kv=None, use_cache=True):
        """
        x:       (B, n, d)   有 cache 時 n=1，只餵最新的 token
        past_kv: (past_k, past_v)，形狀 (B, h, past_len, dk)
        """
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = self._split(q), self._split(k), self._split(v)

        # ★★★ KV Cache 的全部，就是這三行 ★★★
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)     # 把舊的 K 接上新的
            v = torch.cat([past_v, v], dim=2)     # 把舊的 V 接上新的
        present = (k, v) if use_cache else None

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)

        # 有 cache 的時候，q 只有 1 個位置，而 k 有全部，
        # 所以它天然就只看得到「自己和前面」，不需要額外的 causal mask
        if past_kv is None and x.size(1) > 1:
            n = x.size(1)
            mask = torch.tril(torch.ones(n, n, dtype=torch.bool, device=x.device))
            scores = scores.masked_fill(~mask, float("-inf"))

        ctx = scores.softmax(-1) @ v
        B, h, n, dk = ctx.shape
        ctx = ctx.transpose(1, 2).contiguous().view(B, n, h * dk)
        return self.out(ctx), present


def correctness_check():
    """驗證：有 cache 和沒 cache 算出來的結果要一樣。"""
    torch.manual_seed(0)
    d, n = 64, 8
    attn = CachedAttention(d).eval()
    x = torch.randn(1, n, d)

    with torch.no_grad():
        # 沒有 cache：一次全部算
        full, _ = attn(x, use_cache=False)

        # 有 cache：一步一步算
        past, outs = None, []
        for t in range(n):
            out, past = attn(x[:, t:t+1], past_kv=past)
            outs.append(out)
        cached = torch.cat(outs, dim=1)

    diff = (full - cached).abs().max()
    print(f"  一次算完 vs 逐步 + cache   最大差距 {diff:.2e}  "
          f"{'完全一致' if diff < 1e-5 else '不一致'}")
    print("  代表 KV Cache 只是省計算，不改變任何結果。\n")


def speed_benchmark(lengths=(32, 64, 128, 256)):
    """實測快多少。"""
    torch.manual_seed(0)
    d = 256
    attn = CachedAttention(d, num_heads=8).eval()

    print(f"  {'生成長度':<12}{'無 cache (ms)':<18}{'有 cache (ms)':<18}{'加速'}")
    print("  " + "─" * 60)

    for n in lengths:
        x = torch.randn(1, n, d)

        with torch.no_grad():
            # 無 cache：每一步都重算整個序列
            t0 = time.perf_counter()
            for t in range(1, n + 1):
                attn(x[:, :t], use_cache=False)
            no_cache = (time.perf_counter() - t0) * 1000

            # 有 cache
            t0 = time.perf_counter()
            past = None
            for t in range(n):
                _, past = attn(x[:, t:t+1], past_kv=past)
            with_cache = (time.perf_counter() - t0) * 1000

        print(f"  {n:<12}{no_cache:<18.1f}{with_cache:<18.1f}{no_cache/with_cache:.1f}x")

    print("""
  序列越長，差距越大。真實的 LLM 生成幾千個 token，
  沒有 KV Cache 根本不可能用。
""")


def memory_cost():
    """KV Cache 的代價：很吃記憶體。這是第 10 章 GQA 要解決的問題。"""
    print("""
  KV Cache 的代價
  ───────────────
  公式：2 × 層數 × 頭數 × 每頭維度 × 序列長度 × batch × 位元組數
        （2 是因為 K 和 V 各一份）
""")
    print(f"  {'模型':<20}{'層':<6}{'頭':<6}{'頭維度':<10}{'8K 上下文的 KV Cache'}")
    print("  " + "─" * 68)

    for name, L, H, dk in [
        ("GPT-2 small", 12, 12, 64),
        ("LLaMA-7B", 32, 32, 128),
        ("LLaMA-70B (MHA)", 80, 64, 128),
    ]:
        seq, bsz, dtype_bytes = 8192, 1, 2       # fp16
        size = 2 * L * H * dk * seq * bsz * dtype_bytes
        print(f"  {name:<20}{L:<6}{H:<6}{dk:<10}{size/1e9:>10.2f} GB")

    print("""
  一個 70B 模型，光是 KV Cache 就要 20 GB，
  而且這還只是 batch=1、8K 上下文。

  ★ 這就是第 10 章要講的 GQA（Grouped Query Attention）要解決的問題：
    讓多個 Query 頭共用同一組 K、V，記憶體直接砍到八分之一。
""")


def main():
    why_cache()
    print("─" * 4 + " 正確性驗證 " + "─" * 48)
    correctness_check()
    print("─" * 4 + " 效能實測 " + "─" * 50)
    speed_benchmark()
    print("─" * 4 + " 記憶體代價 " + "─" * 48)
    memory_cost()


if __name__ == "__main__":
    main()

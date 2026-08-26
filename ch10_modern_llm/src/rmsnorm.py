"""
10.2.1　RMSNorm，把 LayerNorm 砍掉一半

執行：
    python -m ch10_modern_llm.src.rmsnorm
"""
import time

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    LayerNorm（第 7.5.3，公式 7-5）：
        y = γ ⊙ (x - μ) / sqrt(σ² + ε) + β

    RMSNorm：
        y = γ ⊙ x / sqrt(mean(x²) + ε)

    ★ 砍掉了兩樣東西：
        1. 減平均值 μ（re-centering）
        2. 偏移項 β

      只留下「除以均方根」這個縮放動作。

    ★ 為什麼可以砍？
      論文的觀察是：LayerNorm 之所以有效，主要來自「re-scaling」
      （把數值縮到穩定範圍），而不是「re-centering」（把平均拉到 0）。
      既然如此，那個減平均就是白花的計算。

      實驗結果：效果幾乎一樣，但速度快 10~50%。
      在一個 80 層的模型上，這個省下來的量非常可觀。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))     # 只有 γ，沒有 β

    def _norm(self, x):
        # rsqrt 是「平方根的倒數」，比 1/sqrt() 快
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        # ★ LLaMA 的實作細節：先轉 float32 算，算完再轉回去。
        #   因為 fp16 下平方和很容易溢位。
        return self.weight * self._norm(x.float()).type_as(x)


def compare_math():
    """數學上的差別，用具體數字看。"""
    torch.manual_seed(0)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    ln = nn.LayerNorm(4, elementwise_affine=False)
    rms = RMSNorm(4)

    mu = x.mean(-1, keepdim=True)
    sigma = x.std(-1, keepdim=True, unbiased=False)
    rms_val = x.pow(2).mean(-1, keepdim=True).sqrt()

    print(f"  輸入 x        {x[0].tolist()}")
    print(f"  平均 μ        {mu.item():.4f}")
    print(f"  標準差 σ      {sigma.item():.4f}")
    print(f"  均方根 RMS    {rms_val.item():.4f}\n")

    print(f"  LayerNorm 輸出  {ln(x)[0].numpy().round(4)}")
    print(f"    做法：(x - μ) / σ")
    print(f"  RMSNorm 輸出    {rms(x)[0].detach().numpy().round(4)}")
    print(f"    做法：x / RMS")

    print("""
  可以看到 LayerNorm 的輸出平均是 0（因為它減掉了平均），
  RMSNorm 的輸出平均不是 0（它沒有減）。

  但兩者的「尺度」是類似的，而尺度才是穩定訓練真正需要的東西。
""")


def param_and_speed():
    """參數量和速度的差別。"""
    dim = 4096
    ln = nn.LayerNorm(dim)
    rms = RMSNorm(dim)

    print(f"  維度 {dim}")
    print(f"    LayerNorm 參數  {sum(p.numel() for p in ln.parameters()):>10,}  (γ 和 β)")
    print(f"    RMSNorm 參數    {sum(p.numel() for p in rms.parameters()):>10,}  (只有 γ)")

    x = torch.randn(32, 512, dim)
    print(f"\n  速度實測（輸入 {tuple(x.shape)}，跑 100 次）")

    for name, layer in [("LayerNorm", ln), ("RMSNorm", rms)]:
        # 暖機
        for _ in range(10):
            layer(x)
        t0 = time.perf_counter()
        for _ in range(100):
            layer(x)
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"    {name:<14}{elapsed:>10.1f} ms")

    print("""
  ★ CPU 上差距可能不明顯，GPU 上通常快 10~50%。

    為什麼？因為 LayerNorm 要對每一列掃兩次
    （一次算平均、一次算變異數），RMSNorm 只掃一次。
    在記憶體頻寬受限的情境下，掃描次數就是效能。

    一個 80 層的模型，每層有兩個 norm，一次前向就是 160 次。
    再乘上幾兆個 token 的訓練量，省下來的電費是真金白銀。
""")


def who_uses_it():
    print(f"  {'模型':<24}{'正規化':<16}{'位置'}")
    print("  " + "─" * 56)
    rows = [
        ("Transformer (2017)", "LayerNorm", "Post-LN"),
        ("BERT", "LayerNorm", "Post-LN"),
        ("GPT-2", "LayerNorm", "Pre-LN"),
        ("GPT-3", "LayerNorm", "Pre-LN"),
        ("LLaMA / LLaMA-2 / 3", "RMSNorm", "Pre-LN"),
        ("Qwen / Qwen2", "RMSNorm", "Pre-LN"),
        ("Mistral", "RMSNorm", "Pre-LN"),
        ("Gemma", "RMSNorm", "Pre-LN"),
    ]
    for r in rows:
        print(f"  {r[0]:<24}{r[1]:<16}{r[2]}")

    print("""
  2023 年之後，幾乎所有新模型都是「RMSNorm + Pre-LN」的組合。
  這是第 10 章「零件替換」的第一個例子。
""")


def main():
    print("─" * 4 + " 數學上的差別 " + "─" * 46)
    compare_math()
    print("─" * 4 + " 參數量與速度 " + "─" * 46)
    param_and_speed()
    print("─" * 4 + " 誰在用 " + "─" * 52)
    who_uses_it()


if __name__ == "__main__":
    main()

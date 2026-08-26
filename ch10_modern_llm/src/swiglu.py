"""
10.2.2　SwiGLU，把 FFN 拆成兩條路

執行：
    python -m ch10_modern_llm.src.swiglu
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FFN(nn.Module):
    """第 7 章的 FFN：一條路，放大、激活、縮回。"""

    def __init__(self, dim, hidden=None):
        super().__init__()
        hidden = hidden or dim * 4
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class SwiGLU(nn.Module):
    """
    公式：
        SwiGLU(x) = down( SiLU(gate(x)) ⊙ up(x) )

    ★ 跟第 7 章的差別：
      第 7 章的 FFN 是**一條路**：放大 -> 激活 -> 縮回
      SwiGLU 是**兩條路**：
          gate 這條過 SiLU，當成「開關」
          up   這條不過激活，當成「內容」
          兩條相乘，等於用開關去調節內容要通過多少

      這叫 Gated Linear Unit（閘門線性單元）。

    ★ 有沒有覺得這個結構有點眼熟？
      第 5 章 LSTM 的三道閘門，就是同一個想法：
      用一條路產生 0~1 的權重，去控制另一條路的資訊通過量。

    ★ 一個工程細節：因為多了一個矩陣，為了維持總參數量不變，
      LLaMA 把中間維度從 4d 改成大約 (8/3)d，然後對齊到 256 的倍數。
    """

    def __init__(self, dim, hidden=None, multiple_of=256):
        super().__init__()
        if hidden is None:
            hidden = int(2 * (dim * 4) / 3)                       # 4d 的 2/3
            hidden = multiple_of * ((hidden + multiple_of - 1) // multiple_of)
        self.gate = nn.Linear(dim, hidden, bias=False)     # 閘門
        self.up = nn.Linear(dim, hidden, bias=False)       # 內容
        self.down = nn.Linear(hidden, dim, bias=False)     # 投影回去
        self.hidden = hidden

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


def silu_vs_relu():
    """SiLU（又叫 Swish）長什麼樣。"""
    x = torch.linspace(-4, 4, 17)
    print(f"  {'x':<10}{'ReLU':<12}{'GELU':<12}{'SiLU (Swish)':<14}")
    print("  " + "─" * 50)
    for i in range(0, 17, 2):
        v = x[i].item()
        print(f"  {v:<10.2f}{F.relu(x[i]).item():<12.4f}"
              f"{F.gelu(x[i]).item():<12.4f}{F.silu(x[i]).item():<14.4f}")

    print("""
  SiLU(x) = x · sigmoid(x)

  ★ 跟 ReLU 的差別：
    ReLU 在 x<0 時完全切斷（導數是 0，神經元可能「死掉」）
    SiLU 在 x<0 時給一個小的負值，導數不是 0，梯度還能流

  ★ 跟 GELU 的差別：
    幾乎一樣，SiLU 算起來稍微便宜一點（不用算 erf 或 tanh 近似）
""")


def param_comparison():
    """驗證「維持總參數量不變」這件事。"""
    dim = 4096
    print(f"  d_model = {dim}\n")
    print(f"  {'FFN 類型':<28}{'中間維度':<14}{'參數量':<18}{'相對'}")
    print("  " + "─" * 66)

    ffn = FFN(dim)
    n_ffn = sum(p.numel() for p in ffn.parameters())
    print(f"  {'標準 FFN (4d, 2 矩陣)':<28}{dim*4:<14}{n_ffn:<18,}1.00x")

    naive = SwiGLU(dim, hidden=dim * 4)
    n_naive = sum(p.numel() for p in naive.parameters())
    print(f"  {'SwiGLU 用 4d (3 矩陣)':<28}{dim*4:<14}{n_naive:<18,}{n_naive/n_ffn:.2f}x")

    llama = SwiGLU(dim)
    n_llama = sum(p.numel() for p in llama.parameters())
    print(f"  {'SwiGLU 用 8/3·d (LLaMA)':<28}{llama.hidden:<14}{n_llama:<18,}"
          f"{n_llama/n_ffn:.2f}x")

    print("""
  ★ 直接用 4d 的話參數量會變 1.5 倍（因為多了一個矩陣）。
    LLaMA 把中間維度改成大約 (8/3)d，總參數量就跟原本差不多了。

    這樣的比較才公平：同樣的參數預算下，SwiGLU 的效果比較好。

  ★ 為什麼要對齊到 256 的倍數？
    因為 GPU 的張量核心（Tensor Core）對特定形狀有最佳化，
    維度不對齊會浪費算力。這種「數學上無所謂，工程上很重要」的細節，
    在真實的大模型實作裡到處都是。
""")


def gate_intuition():
    """視覺化閘門在做什麼。"""
    torch.manual_seed(0)
    dim = 8
    swiglu = SwiGLU(dim, hidden=8).eval()
    x = torch.randn(1, dim)

    with torch.no_grad():
        gate_raw = swiglu.gate(x)
        gate_act = F.silu(gate_raw)
        content = swiglu.up(x)
        product = gate_act * content

    print(f"  {'維度':<8}{'gate 原始':<14}{'SiLU(gate)':<14}{'up (內容)':<14}{'相乘結果'}")
    print("  " + "─" * 66)
    for i in range(dim):
        print(f"  {i:<8}{gate_raw[0,i].item():<14.4f}{gate_act[0,i].item():<14.4f}"
              f"{content[0,i].item():<14.4f}{product[0,i].item():<14.4f}")

    print("""
  看第三欄和第五欄的關係：
    gate 接近 0 的維度，內容幾乎被關掉了
    gate 很大的維度，內容幾乎原樣通過

  ★ 這就是「閘門」的意思：模型自己學會決定哪些資訊該通過。

    第 5 章 LSTM 的遺忘門、輸入門，做的是同一件事。
    這本書裡「用一條路控制另一條路」這個模式，這是第二次出現。
""")


def main():
    print("─" * 4 + " SiLU 長什麼樣 " + "─" * 46)
    silu_vs_relu()
    print("─" * 4 + " 參數量比較 " + "─" * 48)
    param_comparison()
    print("─" * 4 + " 閘門在做什麼 " + "─" * 46)
    gate_intuition()


if __name__ == "__main__":
    main()

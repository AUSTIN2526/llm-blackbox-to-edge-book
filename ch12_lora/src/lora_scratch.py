"""
12.2　LoRA 的原理與從零實作

執行：
    python -m ch12_lora.src.lora_scratch
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    ★ 核心公式（12.2.1）：

        h = W₀x + BAx · (α/r)

    W₀ 完全凍住，只訓練 A 和 B。

    ★ 為什麼可以這樣？低秩假設（12.2.2）

      論文的觀察：微調前後的權重改變 ΔW = W_finetuned - W_pretrained，
      它的「秩」非常低。

      白話說：雖然 ΔW 是一個 4096×4096 的大矩陣，
      但它的資訊量其實只有一個 4096×8 加一個 8×4096 那麼多。

      既然如此，那我就直接用兩個瘦長的矩陣來表示這個改變，
      不要去動那個大矩陣。

    ★ 初始化的巧思（12.2.3）

      A 用高斯隨機初始化
      B 初始化成 ★ 全零

      這樣 BA = 0，微調的起點跟原本的模型「完全一樣」。

      如果 A、B 都隨機初始化，模型一開始就被推到一個奇怪的地方，
      等於在還沒學東西之前就先破壞了預訓練的結果。

    ★ 那個 α/r 是什麼（12.3.2）

      它是縮放係數。你改變 r 的時候，BAx 的量級會跟著變，
      這個係數是為了讓「調整 r」和「調整學習率」這兩件事解耦。

      實務上大家都設 α = 2r 或 α = r。
    """

    def __init__(self, base_layer: nn.Linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base = base_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        in_f = base_layer.in_features
        out_f = base_layer.out_features

        # ★ 凍住原本的權重
        for p in self.base.parameters():
            p.requires_grad = False

        # 兩個瘦長的矩陣
        self.lora_A = nn.Parameter(torch.empty(r, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r))     # ★ 全零

        # A 用 Kaiming 初始化（跟 PEFT 的實作一致）
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False

    def forward(self, x):
        base_out = self.base(x)
        if self.merged:
            return base_out
        lora_out = self.dropout(x) @ self.lora_A.T @ self.lora_B.T
        return base_out + lora_out * self.scaling

    @torch.no_grad()
    def merge(self):
        """12.4.4　把 LoRA 合併回原權重。合併後推論零額外開銷。"""
        if self.merged:
            return
        self.base.weight.data += (self.lora_B @ self.lora_A) * self.scaling
        self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if not self.merged:
            return
        self.base.weight.data -= (self.lora_B @ self.lora_A) * self.scaling
        self.merged = False


def why_it_works():
    print("""
  12.2.1　核心公式

      原本：  h = W₀ x
      LoRA：  h = W₀ x + B A x · (α/r)
                  ↑         ↑
                 凍住     只訓練這兩個

  ★ 那個加號，你應該覺得很眼熟了

    第 4 章  ResNet        y = x + F(x)
    第 5 章  LSTM          C_t = f⊙C_{t-1} + i⊙g
    第 7 章  Transformer   x = x + Attention(x)
    第 12 章 LoRA          W = W₀ + BA

    ★ 本書第四次，也是最後一次。

    前三次那個加號是為了「幫梯度鋪路」。
    這一次它的意義不同：它是為了「不要動原本的東西」。

    但形式一樣，而且都有同一個效果：
    起點就是原本的模型，改動是「加上去」的，可以隨時拿掉。
""")


def param_math():
    """算清楚省了多少。"""
    print(f"  {'原始矩陣':<20}{'原參數量':<16}{'r':<6}{'LoRA 參數':<16}{'佔比'}")
    print("  " + "─" * 72)

    for in_f, out_f, label in [(4096, 4096, "Attention Q/K/V/O"),
                               (4096, 11008, "FFN up/gate"),
                               (11008, 4096, "FFN down")]:
        orig = in_f * out_f
        for r in (4, 8, 16, 64):
            lora = r * (in_f + out_f)
            tag = label if r == 4 else ""
            print(f"  {tag:<20}{orig if r==4 else '':<16}{r:<6}{lora:<16,}"
                  f"{lora/orig:.4%}")
        print()

    print("""
  ★ r=8 的時候，LoRA 只有原矩陣的 0.4% 左右。

  再看整個模型的角度：
""")
    print(f"  {'模型':<16}{'總參數':<16}{'LoRA 可訓練 (r=8)':<24}{'佔比'}")
    print("  " + "─" * 68)
    for name, total, d, layers in [
        ("Qwen2-0.5B", 494_000_000, 896, 24),
        ("LLaMA-3-8B", 8_030_000_000, 4096, 32),
        ("LLaMA-2-70B", 70_000_000_000, 8192, 80),
    ]:
        r = 8
        # 只掛在 q_proj 和 v_proj 上（論文的原始設定）
        trainable = layers * 2 * r * (d + d)
        print(f"  {name:<16}{total:<16,}{trainable:<24,}{trainable/total:.4%}")

    print("""
  ★ 萬分之幾。這就是為什麼 LoRA 能把記憶體需求砍到單卡跑得動——

    梯度只要為那萬分之幾算，Adam 狀態也只要為那萬分之幾存。
    原本的權重完全凍住，連梯度都不用算。
""")


def verify_gradients():
    """驗證：只有 A 和 B 收到梯度，W₀ 完全沒動。"""
    torch.manual_seed(0)
    base = nn.Linear(64, 32)
    layer = LoRALinear(base, r=4, alpha=8)

    w_before = base.weight.data.clone()

    x = torch.randn(8, 64)
    layer(x).sum().backward()

    print(f"  {'參數':<20}{'requires_grad':<20}{'梯度範數'}")
    print("  " + "─" * 56)
    for name, p in layer.named_parameters():
        g = f"{p.grad.norm():.6f}" if p.grad is not None else "None（沒有梯度）"
        print(f"  {name:<20}{str(p.requires_grad):<20}{g}")

    print(f"\n  原權重有沒有變動：{not torch.equal(w_before, base.weight.data)}")
    print(f"  可訓練參數 {sum(p.numel() for p in layer.parameters() if p.requires_grad):,}"
          f" / 總參數 {sum(p.numel() for p in layer.parameters()):,}")

    print("""
  ★ base.weight 的 requires_grad 是 False，grad 是 None。
    PyTorch 連它的梯度都不會算——這才是省記憶體的關鍵。

    如果只是「算了梯度但不更新」，記憶體一點都不會省。
""")


def verify_zero_init():
    """驗證 B=0 讓起點跟原模型完全一樣。"""
    torch.manual_seed(0)
    base = nn.Linear(64, 32)
    original = nn.Linear(64, 32)
    original.load_state_dict(base.state_dict())

    layer = LoRALinear(base, r=8, alpha=16)
    x = torch.randn(4, 64)

    with torch.no_grad():
        diff = (layer(x) - original(x)).abs().max().item()

    print(f"  訓練前，LoRA 模型和原模型的輸出差距：{diff:.2e}")
    print(f"  B 矩陣是不是全零：{torch.all(layer.lora_B == 0).item()}")

    # 隨機初始化 B 會怎樣
    with torch.no_grad():
        layer.lora_B.normal_(0, 0.02)
        diff2 = (layer(x) - original(x)).abs().max().item()
    print(f"\n  如果 B 也隨機初始化，差距變成：{diff2:.4f}")

    print("""
  ★ B 初始化成零，讓 BA = 0，起點跟原本的模型完全一樣。

    這件事很重要，因為預訓練模型是花幾百萬美元訓出來的。
    你在還沒學到任何東西之前，就先把它推到一個隨機的方向，
    等於是在自己找麻煩。

  ★ 那為什麼 A 不也初始化成零？
    因為 A 和 B 都是零的話，梯度也會是零（乘法的導數），
    模型永遠學不動。必須有一個是非零的。
""")


def verify_merge():
    """驗證合併前後輸出完全一樣。"""
    torch.manual_seed(0)
    base = nn.Linear(64, 32)
    layer = LoRALinear(base, r=8, alpha=16)

    # 假裝訓練過，讓 B 不是零
    with torch.no_grad():
        layer.lora_B.normal_(0, 0.05)

    x = torch.randn(4, 64)
    with torch.no_grad():
        before = layer(x)
        layer.merge()
        after = layer(x)

    print(f"  合併前後輸出的最大差距：{(before - after).abs().max():.2e}")
    print(f"  合併後推論的額外計算：0（LoRA 分支已經融進 W₀ 裡）")

    with torch.no_grad():
        layer.unmerge()
        restored = layer(x)
    print(f"  拆開之後跟原本的差距：{(before - restored).abs().max():.2e}")

    print("""
  ★ 12.4.4 說「合併之後推論零額外開銷」，就是這個意思。

    W_new = W₀ + BA·(α/r)

    合併之後模型的結構跟原本一模一樣，沒有多出任何一層，
    推論速度完全不受影響。

    ★ 這是 LoRA 相對於 Adapter 這類方法最大的優勢——
      Adapter 會在模型裡插入新的層，推論時永遠要多算那幾層。
""")


def compare_with_full():
    """跟全參數微調的表達力比較。"""
    torch.manual_seed(0)
    in_f, out_f = 128, 128

    # 目標：學會一個特定的 ΔW
    target_delta = torch.randn(out_f, in_f) * 0.1
    x = torch.randn(256, in_f)
    y_target = x @ target_delta.T

    print(f"  任務：用 LoRA 去逼近一個隨機的 ΔW ({out_f}×{in_f})")
    print(f"  這是最不利於 LoRA 的情況（隨機矩陣的秩是滿的）\n")
    print(f"  {'r':<8}{'可訓練參數':<18}{'佔比':<12}{'重建誤差'}")
    print("  " + "─" * 54)

    for r in [1, 2, 4, 8, 16, 32, 64, 128]:
        torch.manual_seed(0)
        A = torch.randn(r, in_f, requires_grad=True) * 0.01
        A = A.detach().requires_grad_(True)
        B = torch.zeros(out_f, r, requires_grad=True)
        opt = torch.optim.Adam([A, B], lr=0.02)

        for _ in range(600):
            opt.zero_grad()
            loss = F.mse_loss(x @ A.T @ B.T, y_target)
            loss.backward()
            opt.step()

        n = r * (in_f + out_f)
        print(f"  {r:<8}{n:<18,}{n/(in_f*out_f):<12.2%}{loss.item():.6f}")

    print("""
  ★ 誤差隨 r 下降，r 夠大就幾乎完美重建。

    但注意這是最不利的情況：目標是一個「隨機」矩陣，秩是滿的。

    真實微調的 ΔW 不是隨機的，它有很強的結構性（低秩假設）。
    論文實測顯示 r=8 就足以捕捉大部分的改變，
    r 從 8 加到 64，效果的提升非常有限。
""")


def main():
    print("─" * 4 + " 12.2.1 核心公式 " + "─" * 46)
    why_it_works()
    print("─" * 4 + " 12.2.2 省了多少參數 " + "─" * 42)
    param_math()
    print("─" * 4 + " 驗證：只有 A、B 收到梯度 " + "─" * 36)
    verify_gradients()
    print("─" * 4 + " 12.2.3 為什麼 B 要初始化成零 " + "─" * 32)
    verify_zero_init()
    print("─" * 4 + " 12.4.4 合併驗證 " + "─" * 46)
    verify_merge()
    print("─" * 4 + " 低秩假設的實驗 " + "─" * 44)
    compare_with_full()


if __name__ == "__main__":
    main()

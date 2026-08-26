"""
12.3　LoRA 的超參數怎麼調

執行：
    python -m ch12_lora.src.hyperparams
"""


def rank():
    """12.3.1　r 該設多少。"""
    print("""
  12.3.1　r 該設多少

  ★ 先講結論：從 8 或 16 開始，不要一開始就衝 128。

  ┌────────┬──────────────────────────────────────────────────┐
  │ r      │ 適合的情境                                       │
  ├────────┼──────────────────────────────────────────────────┤
  │ 4      │ 很簡單的格式調整、資料量很少（幾百筆）           │
  │ 8      │ ★ 大多數任務的起手值                             │
  │ 16     │ 稍微複雜的任務、資料量幾千筆                     │
  │ 32~64  │ 領域適應、要學新的說話風格、資料量上萬           │
  │ 128+   │ ★ 很少需要，而且容易過擬合                       │
  └────────┴──────────────────────────────────────────────────┘

  ★ 一個常見的誤解：「r 越大效果越好」

    不對。論文和實務都顯示，r 從 8 加到 64，效果提升非常有限，
    但過擬合的風險明顯上升。

    原因是低秩假設本來就成立——微調要改的東西「本來就是低秩的」。
    你給它更大的空間，它只會拿去記憶訓練資料的雜訊。

  ★ 什麼時候該加大 r？
    當你的驗證 loss 在很早就停止下降，而訓練 loss 還在降 -> 過擬合，該減小
    當訓練 loss 降不下去，一直卡住 -> 模型容量不夠，該加大
""")


def alpha():
    """12.3.2　alpha 是什麼。"""
    print("""
  12.3.2　alpha 是什麼

      h = W₀x + (α/r) · BAx
                 ^^^^^
                 這個係數

  ★ 它存在的目的是「解耦 r 和學習率」。

    如果沒有 α/r，你把 r 從 8 改成 32，BAx 的量級會跟著變大，
    你就得重新調學習率。有了這個係數，改 r 的時候學習率不用動。

  ★ 實務上怎麼設？

    α = 2r    最常見（r=8 -> α=16，r=16 -> α=32）
    α = r     也很常見，效果差不多

    ★ 真正重要的是「α/r 這個比值」，不是 α 本身。

    比值大 -> LoRA 的影響力大 -> 學得快但容易不穩
    比值小 -> LoRA 的影響力小 -> 穩定但學得慢

  ★ 一個容易搞混的地方
    有人會說「α 是 LoRA 的學習率」。這不精確，但直覺上不算太錯——
    它確實在控制 LoRA 分支的「有效強度」。
""")


def target_modules():
    """12.3.3　target_modules 該掛哪些層。"""
    print("""
  12.3.3　target_modules 該掛哪些層

  # 論文原始設定（最省，但效果有限）
      target_modules = ["q_proj", "v_proj"]

  # 現在的推薦做法（含 FFN，效果最好）
      target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]

  ★ 為什麼現在建議含 FFN？

    第 7.5.1 講過：FFN 佔了三分之二的參數量，而且知識主要存在那裡。
    只掛 Attention 等於只調整「資訊怎麼流動」，
    沒有調整「模型知道什麼、怎麼表達」。

    QLoRA 那篇論文特別做過消融實驗，結論很明確：
    ★ 掛所有線性層的效果最好，而且差距不小。

  ★ 記憶體代價呢？

    含 FFN 的話可訓練參數大約多三倍，
    但因為基數本來就很小（萬分之幾），總記憶體增加很有限。

    這是一筆很划算的交易。
""")

    print(f"  {'設定':<38}{'可訓練參數(7B, r=8)':<24}{'佔比'}")
    print("  " + "─" * 74)
    d, layers, ffn = 4096, 32, 11008
    r = 8
    total = 7_000_000_000

    configs = [
        ("只有 q_proj, v_proj（論文）", 2 * r * (d + d)),
        ("全部 Attention（qkvo）", 4 * r * (d + d)),
        ("Attention + FFN（推薦）", 4 * r * (d + d) + 2 * r * (d + ffn) + r * (ffn + d)),
    ]
    for name, per_layer in configs:
        n = per_layer * layers
        print(f"  {name:<38}{n:<24,}{n/total:.4%}")


def qlora_params():
    """12.3.4　QLoRA。"""
    print("""
  12.3.4　QLoRA，讓 24GB 也能微調 70B

  QLoRA 是三個技術的組合：

  ★ 1. NF4（4-bit NormalFloat）量化

    把底座模型的權重從 fp16 壓到 4 bit，記憶體直接砍到四分之一。

    NF4 不是普通的均勻量化。它利用了一個觀察：
    神經網路的權重近似常態分布。
    所以量化的「格子」不是等距的，而是照常態分布的分位數切——
    權重密集的地方格子密，稀疏的地方格子疏。

    這讓同樣是 4 bit，資訊保留得比均勻量化好很多。

  ★ 2. 雙重量化（Double Quantization）

    量化本身需要存「縮放係數」，這些係數也佔記憶體。
    QLoRA 把這些係數再量化一次。

    聽起來很摳，但在 70B 模型上這能省下大約 3 GB。

  ★ 3. Paged Optimizer

    用 NVIDIA 的統一記憶體，讓 optimizer 狀態在顯示記憶體不夠時
    自動換到 CPU 記憶體。

    這解決了「訓練跑到一半突然 OOM」的問題——
    序列長度不固定時，記憶體用量會有尖峰，這招可以撐過去。

  ★ 關鍵細節：LoRA 的 A、B 矩陣不量化

    底座是 4 bit，但 LoRA 分支是 bf16。
    計算時會把 4 bit 的權重反量化回 bf16 再算。

    所以 QLoRA 是「用計算換記憶體」——它比 LoRA 慢大約 30%，
    但記憶體省很多。

  ★ 什麼時候該用 QLoRA？

    模型放不進你的卡  -> 用
    放得進去          -> ★ 不要用，LoRA 更快而且效果稍好
""")

    print(f"  {'模型':<16}{'fp16':<14}{'8-bit':<14}{'4-bit (NF4)':<16}{'24GB 卡'}")
    print("  " + "─" * 70)
    for name, b in [("0.5B", 0.5), ("7B", 7), ("13B", 13), ("34B", 34), ("70B", 70)]:
        fp16, int8, nf4 = b * 2, b * 1, b * 0.55
        ok = "★ 可以" if nf4 + b * 0.5 < 24 else "不夠"
        print(f"  {name:<16}{fp16:<14.1f}{int8:<14.1f}{nf4:<16.1f}{ok}")


def learning_rate():
    print("""
  學習率

  ★ LoRA 的學習率可以比全參數微調大 10~100 倍。

    全參數微調   1e-5 ~ 5e-5
    LoRA         ★ 1e-4 ~ 3e-4

  為什麼？兩個原因：

    1. LoRA 的參數是「新初始化」的，不像預訓練權重那樣已經在好位置上。
       新參數需要比較大的步伐才學得動。

    2. 底座凍住了，你不可能「破壞」預訓練的知識。
       全參數微調要用小學習率，就是怕把預訓練的東西弄壞。

  ★ 排程建議
    warmup 前 3~10% 的步數，然後 cosine 衰減。
    這是最通用的設定。
""")


def common_config():
    print("""
  ★ 一組可以直接用的起手配置

      from peft import LoraConfig

      config = LoraConfig(
          r=16,
          lora_alpha=32,                  # α = 2r
          lora_dropout=0.05,
          target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"],
          bias="none",                    # ★ 通常不訓練 bias
          task_type="CAUSAL_LM",
      )

      # 訓練參數
      learning_rate = 2e-4
      warmup_ratio = 0.03
      lr_scheduler_type = "cosine"
      num_train_epochs = 3
      gradient_accumulation_steps = 4     # 用來湊有效 batch size

  ★ 這組配置在多數任務上都能拿到不錯的結果。
    先用它跑一次，看結果再決定要調什麼。

    ★ 不要一開始就調五個超參數。一次調一個，才知道是哪個有效。
""")


def main():
    print("─" * 4 + " 12.3.1 r 該設多少 " + "─" * 44)
    rank()
    print("─" * 4 + " 12.3.2 alpha 是什麼 " + "─" * 42)
    alpha()
    print("─" * 4 + " 12.3.3 掛哪些層 " + "─" * 46)
    target_modules()
    print("\n" + "─" * 4 + " 12.3.4 QLoRA " + "─" * 50)
    qlora_params()
    print("\n" + "─" * 4 + " 學習率 " + "─" * 54)
    learning_rate()
    print("─" * 4 + " 起手配置 " + "─" * 52)
    common_config()


if __name__ == "__main__":
    main()

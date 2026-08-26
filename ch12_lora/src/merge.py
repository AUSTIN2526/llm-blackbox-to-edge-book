"""
12.4.4　合併權重與部署

執行：
    python -m ch12_lora.src.merge
"""
import torch
import torch.nn as nn

from .lora_scratch import LoRALinear


def why_merge():
    print("""
  12.4.4　合併與部署

  訓練完之後，你有兩個選擇：

  ┌──────────────────┬────────────────────────┬──────────────────────┐
  │                  │ 不合併（掛 adapter）   │ 合併                 │
  ├──────────────────┼────────────────────────┼──────────────────────┤
  │ 推論速度         │ 稍慢（多一個分支）     │ ★ 完全沒有額外開銷   │
  │ 檔案大小         │ ★ 幾十 MB              │ 跟原模型一樣（GB）   │
  │ 切換不同任務     │ ★ 換 adapter 就好      │ 要換整個模型         │
  │ 同時服務多任務   │ ★ 可以（多 adapter）   │ 不行                 │
  │ 部署到 vLLM 等   │ 要看框架支援           │ ★ 直接支援           │
  └──────────────────┴────────────────────────┴──────────────────────┘

  ★ 建議

    開發、實驗、A/B 測試階段  -> 不合併，方便切換
    正式上線、單一任務        -> 合併，推論最快
    一個底座服務多個任務      -> 不合併，動態載入 adapter
""")


def merge_math():
    """合併的數學：就是把 BA 加回 W₀。"""
    print("""
  合併的數學非常簡單：

      W_new = W₀ + (α/r) · B @ A

  ★ 為什麼可以這樣直接加？

    因為 LoRA 的結構是「線性的」：

        h = W₀x + (α/r)·BAx
          = (W₀ + (α/r)·BA) x

    矩陣乘法對加法有分配律，所以可以把括號提出來。

  ★ 這正是 LoRA 相對於 Adapter 最大的優勢。

    Adapter 是在模型裡「插入新的層」（通常是 down-project + 激活 + up-project），
    中間有非線性，所以永遠合併不回去。推論時一定要多算那幾層。

    LoRA 因為是純線性的，可以完美吸收進原權重。
""")


def demo_merge():
    torch.manual_seed(0)

    base = nn.Linear(256, 256, bias=False)
    layer = LoRALinear(base, r=8, alpha=16)

    # 模擬訓練後的狀態
    with torch.no_grad():
        layer.lora_B.normal_(0, 0.02)

    x = torch.randn(16, 256)

    with torch.no_grad():
        before = layer(x)

    w_orig = base.weight.data.clone()
    layer.merge()

    with torch.no_grad():
        after = layer(x)

    delta = base.weight.data - w_orig
    expected = (layer.lora_B @ layer.lora_A) * layer.scaling

    print(f"  合併前後輸出差距       {(before - after).abs().max():.2e}")
    print(f"  權重改變量 vs BA·(α/r) {(delta - expected).abs().max():.2e}")
    print(f"  ΔW 的秩                {torch.linalg.matrix_rank(delta).item()} "
          f"（LoRA 的 r = {layer.r}）")

    print("""
  ★ 注意最後一行：ΔW 的秩剛好等於 r。

    這直接驗證了 12.2.2 的低秩假設——
    LoRA 學到的權重改變，本質上就是一個秩為 r 的矩陣。
""")


def peft_merge_usage():
    print("""
  用 PEFT 的話（三行）

      from peft import PeftModel
      from transformers import AutoModelForCausalLM

      # 載入底座 + adapter
      base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B",
                                                  torch_dtype=torch.bfloat16)
      model = PeftModel.from_pretrained(base, "./my-lora-adapter")

      # ★ 合併
      merged = model.merge_and_unload()

      # 存成一般的 HF 模型，之後可以直接用 AutoModelForCausalLM 載入
      merged.save_pretrained("./my-merged-model")
      tokenizer.save_pretrained("./my-merged-model")

  ★ 幾個容易踩的坑

    1. ★ 量化的模型不能直接合併
       QLoRA 訓練出來的 adapter，要先用 fp16 載入底座再合併，
       不能在 4-bit 狀態下合併（因為量化權重不能加東西上去）。

    2. ★ dtype 要對齊
       底座是 bf16、adapter 是 fp32 的話，合併時要先統一，
       不然會有精度問題。

    3. ★ 合併之後要重新測試
       合併是無損的（數學上），但如果 dtype 轉換有問題，
       輸出可能會有細微差異。合併後跑一次評估集確認。

  ★ 多 adapter 的用法（不合併）

      model.load_adapter("./adapter-A", adapter_name="task_a")
      model.load_adapter("./adapter-B", adapter_name="task_b")

      model.set_adapter("task_a")     # 切到任務 A
      output_a = model.generate(...)

      model.set_adapter("task_b")     # 切到任務 B
      output_b = model.generate(...)

    ★ 底座模型只有一份，adapter 各幾十 MB。
      這讓「一台機器服務多個微調任務」變得很便宜。

      vLLM 和 TGI 都支援這種 multi-LoRA 服務模式。
""")


def deployment_checklist():
    print("""
  ★ 部署前檢查清單

    1. 合併後的模型在評估集上的表現，跟合併前一樣嗎？
    2. tokenizer 有沒有一起存？（★ 最常忘記的一件事）
    3. chat template 有沒有一起存？
       如果你訓練時用了特定格式，推論時必須用同一套
    4. generation_config 設好了嗎？（max_new_tokens、eos_token_id）
    5. 有沒有測過邊界情況？空輸入、超長輸入、特殊字元
    6. 有沒有測過「訓練資料以外」的問題？
       ★ 檢查通用能力有沒有退化（災難性遺忘）

  ★ 第 6 點特別重要。

    微調很容易讓模型在你的任務上變好，但在其他事情上變笨。
    這叫災難性遺忘（catastrophic forgetting）。

    LoRA 因為只改動很小的一部分，這個問題比全參數微調輕很多，
    但還是會發生，尤其是 r 很大、訓練很久的時候。

    ★ 緩解方法：在訓練資料裡混入 5~10% 的通用對話資料。
""")


def main():
    why_merge()
    print("─" * 4 + " 合併的數學 " + "─" * 50)
    merge_math()
    print("─" * 4 + " 實際驗證 " + "─" * 52)
    demo_merge()
    print("─" * 4 + " PEFT 的用法 " + "─" * 50)
    peft_merge_usage()
    print("─" * 4 + " 部署檢查清單 " + "─" * 48)
    deployment_checklist()


if __name__ == "__main__":
    main()

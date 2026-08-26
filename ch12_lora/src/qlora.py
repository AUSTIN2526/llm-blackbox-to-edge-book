"""
12.3.4　QLoRA 的三個技術（示範版）

真正的 NF4 量化在 bitsandbytes 裡，這裡用純 PyTorch 示範原理。

執行：
    python -m ch12_lora.src.qlora
"""
import torch


def uniform_quantize(x, bits=4):
    """一般的均勻量化：把範圍等分成 2^bits 格。"""
    levels = 2 ** bits
    xmin, xmax = x.min(), x.max()
    scale = (xmax - xmin) / (levels - 1)
    q = ((x - xmin) / scale).round().clamp(0, levels - 1)
    return q * scale + xmin


def nf4_levels():
    """NF4 的 16 個量化點（論文給的數值）。

    ★ 注意它們不是等距的：靠近 0 的地方密，兩端稀疏。
      因為神經網路的權重集中在 0 附近。
    """
    return torch.tensor([
        -1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
        0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0,
    ])


def nf4_quantize(x, block_size=64):
    """NF4 量化（簡化示範版）。

    ★ 兩個關鍵設計：
      1. 分塊：每 64 個數字一組，各自算縮放係數。
         這樣異常值只會影響它那一塊，不會拖累整個張量。
      2. 非均勻的量化點：照常態分布的分位數切。
    """
    levels = nf4_levels().to(x.device)
    flat = x.flatten()
    pad = (block_size - flat.numel() % block_size) % block_size
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, device=x.device)])

    blocks = flat.view(-1, block_size)
    scales = blocks.abs().max(dim=1, keepdim=True).values.clamp(min=1e-8)
    normalized = blocks / scales

    # 找最接近的量化點
    idx = (normalized.unsqueeze(-1) - levels).abs().argmin(-1)
    dequant = levels[idx] * scales

    out = dequant.flatten()[:x.numel()].view(x.shape)
    return out, scales


def compare_quantization():
    """比較均勻量化和 NF4 的誤差。"""
    torch.manual_seed(0)
    # 模擬真實的神經網路權重：近似常態分布
    w = torch.randn(4096, 512) * 0.02

    print(f"  權重張量 {tuple(w.shape)}，{w.numel():,} 個參數")
    print(f"  分布：平均 {w.mean():.6f}，標準差 {w.std():.6f}\n")

    print(f"  {'方法':<24}{'平均絕對誤差':<20}{'相對誤差':<16}{'記憶體'}")
    print("  " + "─" * 72)

    fp16_size = w.numel() * 2 / 1e6
    print(f"  {'fp16（原始）':<24}{'0':<20}{'0':<16}{fp16_size:.2f} MB")

    uni = uniform_quantize(w, 4)
    err_uni = (w - uni).abs().mean().item()
    print(f"  {'均勻 4-bit':<24}{err_uni:<20.8f}"
          f"{err_uni/w.abs().mean().item():<16.2%}{fp16_size/4:.2f} MB")

    nf4, scales = nf4_quantize(w)
    err_nf4 = (w - nf4).abs().mean().item()
    # NF4 要額外存縮放係數
    nf4_size = w.numel() * 0.5 / 1e6 + scales.numel() * 4 / 1e6
    print(f"  {'NF4（QLoRA）':<24}{err_nf4:<20.8f}"
          f"{err_nf4/w.abs().mean().item():<16.2%}{nf4_size:.2f} MB")

    print(f"""
  ★ 同樣是 4 bit，NF4 的誤差比均勻量化小 {err_uni/err_nf4:.1f} 倍。

    原因就是那 16 個量化點不是等距的——
    它們照常態分布的分位數切，讓權重密集的區域有更多格子。

    這是一個「知道資料長什麼樣，就能設計更好的表示法」的漂亮例子。
""")


def double_quantization():
    """雙重量化：把縮放係數再量化一次。"""
    torch.manual_seed(0)
    w = torch.randn(4096, 4096) * 0.02

    _, scales = nf4_quantize(w, block_size=64)

    n_params = w.numel()
    weight_bits = n_params * 0.5                      # 4 bit
    scale_fp32 = scales.numel() * 4                   # 縮放係數用 fp32
    scale_quantized = scales.numel() * 1 + (scales.numel() / 256) * 4   # 再量化成 8 bit

    print(f"  張量 {tuple(w.shape)}，{n_params:,} 個參數")
    print(f"  分塊大小 64，所以有 {scales.numel():,} 個縮放係數\n")
    print(f"  {'項目':<30}{'大小'}")
    print("  " + "─" * 48)
    print(f"  {'4-bit 權重':<30}{weight_bits/1e6:.2f} MB")
    print(f"  {'縮放係數（fp32）':<30}{scale_fp32/1e6:.2f} MB")
    print(f"  {'縮放係數（再量化成 8bit）':<30}{scale_quantized/1e6:.2f} MB")
    print(f"\n  雙重量化省下 {(scale_fp32 - scale_quantized)/1e6:.2f} MB "
          f"（這個張量）")

    # 推算到 70B
    ratio = (scale_fp32 - scale_quantized) / n_params
    print(f"  推算到 70B 模型：約省 {ratio * 70e9 / 1e9:.2f} GB")

    print("""
  ★ 每個參數平均省下的位元數很小（大約 0.37 bit），
    但乘上 700 億個參數，就是幾個 GB。

    這種「摳到極致」的工程，正是 QLoRA 能讓 70B 在單卡上跑起來的原因。
""")


def why_lora_not_quantized():
    print("""
  ★ 一個關鍵設計：LoRA 的 A、B 不量化

    底座權重  4 bit (NF4)      ← 凍住，不訓練
    LoRA A、B bf16             ← 要訓練，必須保持精度

  為什麼？

    量化的權重不能直接做梯度更新——4 bit 的解析度太粗，
    小小的梯度更新會被量化誤差整個吃掉。

    所以 QLoRA 的做法是：
      前向傳播時，把 4 bit 的權重反量化回 bf16，跟輸入相乘
      LoRA 分支全程用 bf16
      反向傳播時，梯度只流到 A 和 B

  ★ 代價：反量化要花時間，所以 QLoRA 比 LoRA 慢大約 30%。

    這是一筆「用計算換記憶體」的交易。
    如果你的卡放得下 fp16 的模型，就不要用 QLoRA。
""")


def usage():
    print("""
  實務用法（三行）

      from transformers import AutoModelForCausalLM, BitsAndBytesConfig
      import torch

      bnb_config = BitsAndBytesConfig(
          load_in_4bit=True,
          bnb_4bit_quant_type="nf4",              # ★ 用 NF4 不用 fp4
          bnb_4bit_compute_dtype=torch.bfloat16,  # ★ 計算時反量化成 bf16
          bnb_4bit_use_double_quant=True,         # ★ 雙重量化
      )

      model = AutoModelForCausalLM.from_pretrained(
          "meta-llama/Llama-3-8B",
          quantization_config=bnb_config,
          device_map="auto",
      )

      # 接著就跟一般的 LoRA 一樣
      from peft import prepare_model_for_kbit_training, get_peft_model, LoraConfig
      model = prepare_model_for_kbit_training(model)
      model = get_peft_model(model, lora_config)

  ★ 注意 prepare_model_for_kbit_training 這一步不能省。
    它會處理 layer norm 的精度、開啟梯度檢查點、
    以及讓 embedding 層的輸出可以接受梯度。

  ★ bitsandbytes 只支援 Linux + NVIDIA GPU。
    Windows 要用 WSL，Mac 目前不支援。
""")


def main():
    print("─" * 4 + " NF4 vs 均勻量化 " + "─" * 46)
    compare_quantization()
    print("─" * 4 + " 雙重量化 " + "─" * 52)
    double_quantization()
    print("\n" + "─" * 4 + " 為什麼 LoRA 不量化 " + "─" * 44)
    why_lora_not_quantized()
    print("─" * 4 + " 實務用法 " + "─" * 52)
    usage()


if __name__ == "__main__":
    main()

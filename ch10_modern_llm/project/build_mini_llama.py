"""
第 10 章　章末專案：從零蓋一個 Mini-LLaMA
============================================

做什麼
------
train      訓練一個真的能生成文字的 Mini-LLaMA（字元級語言模型）
ablation   逐項消融：把 RMSNorm 換回 LayerNorm、SwiGLU 換回 FFN⋯看差多少
inspect    用第 8 章的方法解剖真實的 LLaMA / Qwen，驗證你學的東西
memory     算 KV Cache 記憶體，比較 MHA / GQA / MQA

為什麼值得做
------------
1. 你會親手把第 10 章的五個零件全部組起來，而且它真的能生成文字
2. ablation 會告訴你每個零件到底貢獻了什麼（而不是「論文說比較好」）
3. inspect 讓你確認：真實的 LLaMA 就是你剛剛寫的這個東西，只是大很多

執行
----
    python ch10_modern_llm/project/build_mini_llama.py train
    python ch10_modern_llm/project/build_mini_llama.py train --use-moe
    python ch10_modern_llm/project/build_mini_llama.py ablation
    python ch10_modern_llm/project/build_mini_llama.py memory
    python ch10_modern_llm/project/build_mini_llama.py inspect --model Qwen/Qwen2-0.5B
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from ch10_modern_llm.src.mini_llama import MiniLlama, compare_with_ch7
from common import get_device, set_seed

HERE = Path(__file__).parent
CKPT = HERE / "mini_llama.pt"

# 訓練語料：就用這本書的內容，讓模型學會講「這本書的話」
CORPUS = """深度學習是機器學習的一個分支，它使用多層神經網路來學習資料的表示。
神經元把每個輸入乘上權重，全部加總，再加上偏差，最後得到結果。
激活函數提供非線性，沒有它，堆一百層線性層還是等於一層線性層。
反向傳播的核心是鏈鎖法則，把損失對每一層參數的梯度一層一層往回推。
梯度下降的更新公式是權重減去學習率乘上梯度。學習率太大會讓損失震盪。
卷積神經網路用局部連接和權重共享，解決了全連接層參數量爆炸的問題。
卷積核就是一個 n-gram 偵測器，它在序列上滑動，尋找特定的模式。
殘差連接讓梯度多了一條直達的路，沒有它，深層網路根本訓練不起來。
循環神經網路的隱藏狀態像一張便條紙，每讀一個字就更新一次。
長短期記憶網路用三道閘門管理記憶，那條加法路徑讓梯度可以直接流回去。
序列到序列模型有一個資訊瓶頸，一個固定大小的向量裝不下一整句話。
注意力機制的三個步驟是算分數、正規化、加權平均。它讓模型學會回頭看。
自注意力的公式是查詢乘上鍵的轉置除以根號維度，再做正規化，最後乘上值。
多頭注意力不是把模型變胖，而是把維度切開，總參數量完全一樣。
位置編碼是必要的，因為自注意力是集合運算，本身完全不知道字的順序。
前饋網路佔了整個模型大約三分之二的參數量，知識主要存在這裡。
因果遮罩遮住未來的資訊，沒有它，模型只要學會照抄就能拿到滿分。
鍵值快取把算過的鍵和值存起來，讓生成的複雜度從平方降到線性。
分詞器把文字切成子詞，詞彙表不用很大，但幾乎不會遇到未知的詞。
詞嵌入就是一張查找表，它沒有做任何計算，只是把編號換成向量。
均方根正規化把層正規化砍掉一半，不減平均值也不要偏移項，速度更快。
門控線性單元把前饋網路拆成兩條路，一條當閘門，一條當內容，相乘之後投影回去。
旋轉位置編碼把位置變成旋轉角度，兩個向量的點積只跟相對距離有關。
分組查詢注意力讓多個查詢頭共用同一組鍵和值，記憶體用量大幅降低。
混合專家模型有很多專家但每次只啟動幾個，參數變大但計算量不變。
預訓練學會語言，監督式微調學會格式，人類回饋強化學習學會什麼叫好。
低秩適應的核心假設是微調的改動是低秩的，可以用兩個瘦長的矩陣表示。
""" * 30


class CharDataset:
    """字元級資料集。夠簡單，可以在 CPU 上幾分鐘內看到模型真的學會東西。"""

    def __init__(self, text, seq_len=64):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
        self.seq_len = seq_len

    @property
    def vocab_size(self):
        return len(self.chars)

    def __len__(self):
        return len(self.data) - self.seq_len - 1

    def get_batch(self, batch_size, device, generator=None):
        idx = torch.randint(len(self), (batch_size,), generator=generator)
        x = torch.stack([self.data[i:i + self.seq_len] for i in idx])
        y = torch.stack([self.data[i + 1:i + self.seq_len + 1] for i in idx])
        return x.to(device), y.to(device)

    def encode(self, s):
        return torch.tensor([[self.stoi[c] for c in s if c in self.stoi]], dtype=torch.long)

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)


# ─────────────────────────────────────────────────────────
def build_and_train(args, model_kwargs=None, quiet=False):
    set_seed(args.seed)
    device = get_device()
    ds = CharDataset(CORPUS, args.seq_len)

    kwargs = dict(vocab_size=ds.vocab_size, dim=args.dim,
                  num_layers=args.num_layers, num_heads=args.num_heads,
                  num_kv_heads=args.num_kv_heads, max_seq_len=args.seq_len,
                  use_moe=args.use_moe)
    kwargs.update(model_kwargs or {})
    model = MiniLlama(**kwargs).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=0.1, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)

    if not quiet:
        print(f"裝置 {device} | 詞彙表 {ds.vocab_size} | "
              f"參數 {sum(p.numel() for p in model.parameters()):,}")
        print(f"dim={args.dim} layers={args.num_layers} heads={args.num_heads} "
              f"kv_heads={args.num_kv_heads} moe={args.use_moe}\n")
        print(f"{'step':<10}{'loss':<14}{'perplexity':<14}{'lr'}")
        print("─" * 50)

    g = torch.Generator().manual_seed(args.seed)
    model.train()
    t0 = time.perf_counter()
    losses = []

    for step in range(1, args.steps + 1):
        x, y = ds.get_batch(args.batch_size, device, g)
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        sched.step()
        losses.append(loss.item())

        if not quiet and (step % max(1, args.steps // 10) == 0 or step == 1):
            avg = sum(losses[-50:]) / len(losses[-50:])
            print(f"{step:<10}{avg:<14.4f}{torch.exp(torch.tensor(avg)):<14.2f}"
                  f"{sched.get_last_lr()[0]:.2e}")

    elapsed = time.perf_counter() - t0
    final = sum(losses[-50:]) / len(losses[-50:])
    return model, ds, final, elapsed


def train(args):
    model, ds, final_loss, elapsed = build_and_train(args)
    torch.save({"model_state": model.state_dict(), "stoi": ds.stoi,
                "config": {"dim": args.dim, "num_layers": args.num_layers,
                           "num_heads": args.num_heads,
                           "num_kv_heads": args.num_kv_heads,
                           "seq_len": args.seq_len, "use_moe": args.use_moe}},
               CKPT)
    print(f"\n訓練完成，耗時 {elapsed:.1f} 秒，模型已存到 {CKPT.name}")

    # ── 生成看看 ──
    device = get_device()
    print("\n── 生成測試 " + "─" * 48)
    for prompt in ["注意力", "殘差連接", "旋轉位置編碼", "分組查詢"]:
        ids = ds.encode(prompt).to(device)
        out = model.generate(ids, max_new_tokens=50, temperature=0.7, top_k=20)
        print(f"  「{prompt}」 -> {ds.decode(out[0])}")

    print("""
── 它學到了什麼 ──────────────────────────────────
  這個模型只有幾十萬參數、訓練幾分鐘，所以生成的東西一定不完美。

  但你應該看得到：
    1. 它學會了中文的字元組合（不會吐出亂碼）
    2. 它學會了這份語料的用詞和句型
    3. 給它「注意力」開頭，它會接出跟注意力相關的內容

  ★ 重點不是它生成得多好，而是：
    你剛剛用第 10 章的五個零件，蓋出了一個能生成文字的語言模型。
    真的 LLaMA 跟它的差別只有規模——架構是一樣的。
""")
    compare_with_ch7()


# ─────────────────────────────────────────────────────────
def ablation(args):
    """★ 逐項消融：每個零件到底貢獻了什麼。"""
    import torch.nn as nn

    from ch10_modern_llm.src.mini_llama import MiniLlamaBlock
    from ch10_modern_llm.src.rmsnorm import RMSNorm
    from ch10_modern_llm.src.swiglu import FFN, SwiGLU

    print("=" * 72)
    print(" 消融實驗　把現代零件一個一個換回 2017 年的版本")
    print("=" * 72)
    print(f"  設定：{args.steps} 步、dim={args.dim}、{args.num_layers} 層\n")

    results = {}

    # 1. 完整版
    print("[1/5] 完整 Mini-LLaMA（RMSNorm + SwiGLU + RoPE + GQA）")
    model, ds, loss, t = build_and_train(args, quiet=True)
    n = sum(p.numel() for p in model.parameters())
    results["完整版"] = (loss, t, n)
    print(f"      loss {loss:.4f}  |  {t:.1f}s  |  {n:,} 參數\n")

    # 2. RMSNorm -> LayerNorm
    print("[2/5] RMSNorm 換回 LayerNorm")
    orig_norm = MiniLlamaBlock.__init__
    loss2, t2, n2 = _swap_norm(args)
    results["用 LayerNorm"] = (loss2, t2, n2)
    print(f"      loss {loss2:.4f}  |  {t2:.1f}s  |  {n2:,} 參數")
    print(f"      ★ 10.2.1：效果差不多，但 LayerNorm 多掃一次記憶體\n")

    # 3. SwiGLU -> 標準 FFN
    print("[3/5] SwiGLU 換回標準 FFN")
    loss3, t3, n3 = _swap_ffn(args)
    results["用標準 FFN"] = (loss3, t3, n3)
    print(f"      loss {loss3:.4f}  |  {t3:.1f}s  |  {n3:,} 參數")
    print(f"      ★ 10.2.2：SwiGLU 多了閘門路徑，同參數預算下通常較好\n")

    # 4. GQA -> MHA
    print("[4/5] GQA 換成 MHA（每個頭一組 KV）")
    model4, _, loss4, t4 = build_and_train(
        args, model_kwargs={"num_kv_heads": args.num_heads}, quiet=True)
    n4 = sum(p.numel() for p in model4.parameters())
    results["用 MHA"] = (loss4, t4, n4)
    print(f"      loss {loss4:.4f}  |  {t4:.1f}s  |  {n4:,} 參數")
    print(f"      ★ 10.3：效果接近，但 KV Cache 大 {args.num_heads // args.num_kv_heads} 倍\n")

    # 5. MQA
    print("[5/5] 改成 MQA（全部頭共用一組 KV）")
    model5, _, loss5, t5 = build_and_train(
        args, model_kwargs={"num_kv_heads": 1}, quiet=True)
    n5 = sum(p.numel() for p in model5.parameters())
    results["用 MQA"] = (loss5, t5, n5)
    print(f"      loss {loss5:.4f}  |  {t5:.1f}s  |  {n5:,} 參數")
    print(f"      ★ 10.3：最省記憶體，但效果通常有可見的損失\n")

    print("=" * 72)
    print(f"  {'設定':<20}{'最終 loss':<16}{'訓練時間':<14}{'參數量'}")
    print("  " + "─" * 64)
    for name, (l, tm, np_) in results.items():
        print(f"  {name:<20}{l:<16.4f}{tm:<14.1f}{np_:,}")

    print("""
=====================================================================
 消融實驗告訴我們什麼
=====================================================================
  ★ 首先要誠實：這個模型太小、訓練太短，
    loss 的差異很可能在雜訊範圍內。不要過度解讀。

  真正的重點是理解「為什麼要換」：

    RMSNorm   不是為了效果，是為了**速度**（少掃一次記憶體）
    SwiGLU    是為了效果（同參數量下表達力更好）
    RoPE      是為了**長度外推**（能處理訓練時沒見過的長度）
    GQA       不是為了效果，是為了**推論記憶體**（KV Cache 砍到 1/8）
    Pre-LN    是為了**好訓練**（深層時不用 warmup 也不太會發散）

  ★ 這五個改動裡，只有 SwiGLU 是為了「模型更聰明」，
    其他四個都是為了「更快、更省、更好訓練」。

    這正是 10.1 的重點：
    現代 LLM 的進步，工程佔的比重遠大於架構創新。
""")


def _swap_norm(args):
    """把 RMSNorm 換成 LayerNorm 再訓一次。"""
    import ch10_modern_llm.src.mini_llama as mm
    from ch10_modern_llm.src.rmsnorm import RMSNorm

    orig = mm.RMSNorm
    mm.RMSNorm = nn.LayerNorm
    try:
        model, _, loss, t = build_and_train(args, quiet=True)
        n = sum(p.numel() for p in model.parameters())
    finally:
        mm.RMSNorm = orig
    return loss, t, n


def _swap_ffn(args):
    """把 SwiGLU 換成標準 FFN 再訓一次。"""
    import ch10_modern_llm.src.mini_llama as mm
    from ch10_modern_llm.src.swiglu import FFN

    orig = mm.SwiGLU
    mm.SwiGLU = FFN
    try:
        model, _, loss, t = build_and_train(args, quiet=True)
        n = sum(p.numel() for p in model.parameters())
    finally:
        mm.SwiGLU = orig
    return loss, t, n


# ─────────────────────────────────────────────────────────
def memory(args):
    """算 KV Cache 記憶體。"""
    print("=" * 72)
    print(" KV Cache 記憶體試算")
    print("=" * 72)
    print("""  公式
    2 × 層數 × KV頭數 × 頭維度 × 序列長度 × batch × 位元組數
    （2 是因為 K 和 V 各存一份）
""")
    print(f"  {'模型':<28}{'層':<6}{'Q頭':<6}{'KV頭':<7}"
          f"{'4K':<10}{'32K':<10}{'128K'}")
    print("  " + "─" * 74)

    configs = [
        ("LLaMA-1-65B (MHA)", 80, 64, 64, 128),
        ("LLaMA-2-70B (GQA-8)", 80, 64, 8, 128),
        ("LLaMA-3-8B (GQA-4)", 32, 32, 8, 128),
        ("Mistral-7B (GQA-4)", 32, 32, 8, 128),
        ("Qwen2-7B", 28, 28, 4, 128),
        ("假想 MQA-70B", 80, 64, 1, 128),
    ]
    for name, L, qh, kvh, dk in configs:
        sizes = []
        for seq in (4096, 32768, 131072):
            sizes.append(2 * L * kvh * dk * seq * 1 * 2 / 1e9)
        print(f"  {name:<28}{L:<6}{qh:<6}{kvh:<7}"
              f"{sizes[0]:<10.2f}{sizes[1]:<10.2f}{sizes[2]:.2f}   (GB)")

    print("""
  ★ 看第一行和第二行的對比。
    LLaMA-2-70B 比 LLaMA-1-65B 更大，但 KV Cache 小了八倍。

  ★ 為什麼這件事對營運這麼重要？
    推論服務要同時處理很多請求。KV Cache 小八倍，
    代表同一張卡可以服務八倍的使用者。這直接就是成本。

  ★ 還有一個 batch 的維度沒算進去。
    上表都是 batch=1。實際服務時 batch=32 的話，全部乘以 32。
""")


def inspect_real(args):
    """用第 8 章的方法解剖真實的現代模型。"""
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError:
        print("需要 transformers：pip install transformers")
        return

    name = args.model
    print("=" * 72)
    print(f" 解剖 {name}")
    print("=" * 72)

    cfg = AutoConfig.from_pretrained(name)

    print("\n── config 裡的關鍵欄位 " + "─" * 44)
    fields = [
        ("hidden_size", "d_model"),
        ("num_hidden_layers", "層數"),
        ("num_attention_heads", "Q 頭數"),
        ("num_key_value_heads", "★ KV 頭數（GQA 的關鍵）"),
        ("intermediate_size", "FFN 中間維度"),
        ("hidden_act", "★ 激活函數"),
        ("rms_norm_eps", "★ 有這個代表用 RMSNorm"),
        ("rope_theta", "★ RoPE 的 base"),
        ("rope_scaling", "★ 長度外推設定"),
        ("max_position_embeddings", "最大長度"),
        ("vocab_size", "詞彙表"),
        ("tie_word_embeddings", "權重綁定"),
    ]
    for key, desc in fields:
        val = getattr(cfg, key, None)
        if val is not None:
            print(f"  {key:<28}{str(val):<22}{desc}")

    # 診斷
    print("\n── 技術診斷 " + "─" * 54)
    qh = getattr(cfg, "num_attention_heads", 0)
    kvh = getattr(cfg, "num_key_value_heads", qh)
    if kvh == qh:
        print(f"  注意力      MHA（{qh} 個頭各有自己的 KV）")
    elif kvh == 1:
        print(f"  注意力      MQA（{qh} 個 Q 頭共用 1 組 KV）")
    else:
        print(f"  注意力      ★ GQA（{qh} 個 Q 頭共用 {kvh} 組 KV，"
              f"KV Cache 省 {qh//kvh} 倍）")

    if hasattr(cfg, "rms_norm_eps"):
        print(f"  正規化      ★ RMSNorm（10.2.1）")
    act = getattr(cfg, "hidden_act", "")
    if "silu" in str(act):
        print(f"  FFN         ★ SwiGLU 家族（10.2.2），激活函數是 {act}")
    if hasattr(cfg, "rope_theta"):
        print(f"  位置編碼    ★ RoPE，base={cfg.rope_theta}（10.2.3）")
    scaling = getattr(cfg, "rope_scaling", None)
    if scaling:
        print(f"  長度外推    ★ {scaling}（10.6）")
    if getattr(cfg, "num_local_experts", None) or getattr(cfg, "num_experts", None):
        n_e = getattr(cfg, "num_local_experts", None) or cfg.num_experts
        print(f"  MoE         ★ {n_e} 個專家（10.5）")

    # 參數量估算
    d = getattr(cfg, "hidden_size", 0)
    L = getattr(cfg, "num_hidden_layers", 0)
    V = getattr(cfg, "vocab_size", 0)
    ffn = getattr(cfg, "intermediate_size", d * 4)
    dk = d // max(qh, 1)
    per_layer = (d*d + 2*kvh*dk*d + d*d) + 3*d*ffn      # attn + swiglu
    est = L * per_layer + V * d
    print(f"\n  參數量估算  {est/1e9:.2f}B（不含 norm 和 bias）")

    if args.load_model:
        print("\n  正在載入模型（可能需要一點時間）...")
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
        actual = sum(p.numel() for p in model.parameters())
        print(f"  實際參數量  {actual:,}（{actual/1e9:.2f}B）")

        print("\n── 模組樹（第一層） " + "─" * 46)
        for n, m in model.named_children():
            print(f"  {n:<24}{type(m).__name__}")
            for sn, sm in m.named_children():
                if isinstance(sm, nn.ModuleList):
                    print(f"    {sn:<22}{type(sm).__name__} ({len(sm)} 個)")
                    for ssn, ssm in sm[0].named_children():
                        print(f"      {ssn:<20}{type(ssm).__name__}")
                else:
                    print(f"    {sn:<22}{type(sm).__name__}")

    print("""
  ★ 對照一下你自己寫的 MiniLlama：

      MiniLlama.tok_emb          -> model.embed_tokens
      MiniLlamaBlock             -> LlamaDecoderLayer
      GroupedQueryAttention      -> LlamaAttention (q/k/v/o_proj)
      SwiGLU                     -> LlamaMLP (gate/up/down_proj)
      RMSNorm                    -> LlamaRMSNorm
      RotaryEmbedding            -> LlamaRotaryEmbedding

    連命名都幾乎一樣。你剛剛真的蓋出了一個 LLaMA，只是小很多。
""")


def main():
    ap = argparse.ArgumentParser(description="第 10 章章末專案：Mini-LLaMA")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_train_args(p):
        p.add_argument("--steps", type=int, default=600)
        p.add_argument("--batch-size", type=int, default=16)
        p.add_argument("--seq-len", type=int, default=64)
        p.add_argument("--dim", type=int, default=192)
        p.add_argument("--num-layers", type=int, default=4)
        p.add_argument("--num-heads", type=int, default=6)
        p.add_argument("--num-kv-heads", type=int, default=2)
        p.add_argument("--lr", type=float, default=3e-3)
        p.add_argument("--use-moe", action="store_true")
        p.add_argument("--seed", type=int, default=42)

    p = sub.add_parser("train"); add_train_args(p); p.set_defaults(func=train)
    p = sub.add_parser("ablation"); add_train_args(p); p.set_defaults(func=ablation)
    p = sub.add_parser("memory"); p.set_defaults(func=memory)

    p = sub.add_parser("inspect")
    p.add_argument("--model", default="Qwen/Qwen2-0.5B")
    p.add_argument("--load-model", action="store_true", help="真的下載模型看模組樹")
    p.set_defaults(func=inspect_real)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

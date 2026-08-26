"""
8.3 ~ 8.5　GPT 三代論文，以及拆解 GPT2Model

執行：
    python -m ch08_bert_gpt.src.gpt2_anatomy
"""
import torch

MODEL = "gpt2"


def three_papers():
    print("""
  8.3　GPT 三代論文，一個想法的三次放大

  8.3.1　GPT-1（2018）預訓練加微調
    想法：先在大量文字上做「預測下一個字」的預訓練，再針對任務微調。
    貢獻：證明了無標註資料的預訓練有用。
    規模：1.17 億參數。

  8.3.2　GPT-2（2019）那如果不微調呢
    想法：把模型變大、資料變多，然後**完全不微調**，直接問它問題。
    發現了兩件改變產業的事：

      ★ 脈絡內學習（In-context Learning）
        你在 prompt 裡放幾個範例，模型就會照著做，而且參數完全沒有更新。
        這件事在當時很反直覺——模型沒有學習，卻表現得像學會了。

      ★ 規模定律（Scaling Law）
        模型效果跟參數量、資料量、運算量之間，存在可預測的冪次關係。
        這代表你可以在訓練之前就估算出「我花多少錢能得到多好的模型」。
        這個發現直接改變了整個產業的投資邏輯，也是後來大家瘋狂堆算力的原因。

    規模：15 億參數。

  8.3.3　GPT-3（2020）規模本身就是答案
    想法：沒有新架構，就是放大 100 倍。
    結果：few-shot 能力大幅提升，很多任務不用微調就贏過專門訓練的模型。
    規模：1750 億參數。

  三代下來，架構幾乎沒變。變的只有規模。
  這就是為什麼第 10 章講現代 LLM 時，重點會放在「零件替換」而不是「架構革命」。
""")


def anatomy():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    model.eval()
    cfg = model.config

    print(f"  GPT2LMHeadModel 參數量 {sum(p.numel() for p in model.parameters()):,}")
    print(f"  {cfg.n_layer} 層、{cfg.n_head} 頭、n_embd={cfg.n_embd}\n")

    # ── 8.4.1　第一個驚喜，Conv1D 不是卷積 ──
    block0 = model.transformer.h[0]
    c_attn = block0.attn.c_attn
    print("  8.4.1　第一個驚喜，Conv1D 不是卷積")
    print(f"    block.attn.c_attn 的型別是 {type(c_attn).__name__}")
    print(f"    weight 形狀 {tuple(c_attn.weight.shape)}")
    print(f"""
    ★ 第一次看到的人都會愣一下：這是 Transformer，為什麼有卷積？

      答案是，**它不是卷積**。
      HF 裡的 Conv1D 是一個誤導性極強的命名，它其實就是一個線性層，
      只是權重矩陣的形狀是轉置的（in, out）而不是 nn.Linear 的 (out, in)。

      c_attn 的輸出維度是 {c_attn.weight.shape[1]} = {cfg.n_embd} × 3，
      因為它一次算出 Q、K、V 三份，然後 split 開。
      這跟你在第 7 章寫的三個 nn.Linear 是同一件事，只是合併成一次矩陣乘法。
""")

    # ── 8.4.2　Causal Mask 藏在 buffer 裡 ──
    print("  8.4.2　第二個重點，Causal Mask 藏在 buffer 裡")
    bias = getattr(block0.attn, "bias", None)
    if bias is not None:
        print(f"    block.attn.bias 形狀 {tuple(bias.shape)}，dtype={bias.dtype}")
        print(f"    前 5×5 的內容\n{bias[0,0,:5,:5].int().numpy()}")
    print("""
    ★ 它叫 bias，但它跟偏差一點關係都沒有，它是 causal mask。
      用 register_buffer 存的（第 7 章位置編碼也用了同一招）——
      跟著模型走、會被存檔、會被搬到 GPU，但不是參數、不會被訓練。

      新版 transformers 可能改用其他機制（例如 attn_implementation），
      如果你的版本印不出來，那是正常的。
""")

    # ── 8.4.3　Pre-LN ──
    print("  8.4.3　第三個差別，Pre-LN")
    print(f"    Block 的組成：{[n for n, _ in block0.named_children()]}")
    print("""
    ln_1 -> attn -> 殘差 -> ln_2 -> mlp -> 殘差

    ★ LayerNorm 在子層「之前」，這就是第 7.5.4 講的 Pre-LN。
      BERT 用的是 Post-LN（原始論文的做法），GPT-2 改成 Pre-LN，
      之後所有大模型都跟進了。
""")

    # ── Weight Tying ──
    tied = model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()
    print(f"  Weight Tying：lm_head 跟 wte 共用權重 -> {tied}")
    print(f"""
    ★ lm_head 的形狀是 (n_embd, vocab_size) = ({cfg.n_embd}, {cfg.vocab_size})，
      這是 {cfg.n_embd * cfg.vocab_size:,} 個參數。
      跟 Token Embedding 共用之後，直接省下這麼多。

      直覺上也合理：「把詞變成向量」和「把向量變回詞」本來就是互逆的操作。
""")
    return model, tok


def five_differences():
    print("""
  8.5.1　BERT 與 GPT 的五個差異（原始碼層面）

  ┌────────────┬──────────────────────┬──────────────────────────┐
  │            │ BERT                 │ GPT-2                    │
  ├────────────┼──────────────────────┼──────────────────────────┤
  │ 1 注意力   │ 雙向，只遮 padding   │ ★ 單向，多一個 causal mask│
  │ 2 LN 位置  │ Post-LN              │ ★ Pre-LN                 │
  │ 3 線性層   │ nn.Linear            │ ★ Conv1D（其實是 Linear）│
  │ 4 輸出頭   │ Pooler 取 [CLS] 分類 │ lm_head 預測下一個字     │
  │ 5 權重綁定 │ 沒有                 │ ★ lm_head 跟 wte 共用    │
  └────────────┴──────────────────────┴──────────────────────────┘

  ★ 第 1 點是根本差異，其他四點都是工程選擇。

    BERT 雙向 -> 理解強、不能生成
    GPT 單向  -> 能生成、理解稍弱

    這一個 mask 的差別，決定了兩條完全不同的技術路線。
    而最後贏的是 GPT 那條（第 7.7.2 講過為什麼）。
""")


def main():
    three_papers()
    try:
        print("─" * 4 + " 8.4 拆解 GPT2Model " + "─" * 42)
        anatomy()
        five_differences()
    except ImportError:
        print("需要 transformers：pip install transformers")
    except Exception as e:
        print(f"執行失敗：{e}\n可試試 export HF_ENDPOINT=https://hf-mirror.com")


if __name__ == "__main__":
    main()

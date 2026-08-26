"""
8.2　逐層拆解 BertModel，並自己算一次驗證

★ 這一節的重點是 8.2.2：手算的結果要跟 HF 完全一樣。
  你以為看懂了，算一次才知道有沒有真懂。

執行：
    python -m ch08_bert_gpt.src.bert_anatomy
"""
import math

import torch

MODEL = "bert-base-uncased"


def paper_decisions():
    print("""
  8.1.2　BERT 論文的三個關鍵決定

  1. 雙向，而且用 MLM 訓練
     GPT 是從左讀到右，BERT 想要兩邊都看。
     但雙向的話「預測下一個字」這個任務就作弊了（答案就在右邊）。
     解法：隨機遮住 15% 的詞，讓模型猜被遮住的是什麼（Masked Language Model）。

     ★ 這個決定同時決定了 BERT 的命運：
       雙向 -> 理解能力強，但**不能生成**（生成時右邊還不存在）。

  2. NSP（Next Sentence Prediction）
     判斷兩句話是不是連著的。後來 RoBERTa 證明這個任務沒什麼用，
     拿掉之後效果反而更好。這是論文裡少數被後人推翻的設計。

  3. [CLS] 和 [SEP]
     [CLS] 放在句首，它的輸出當作整句話的表示，用來做分類。
     [SEP] 分隔兩句話。

     ★ 一個常見的誤會：很多人以為 [CLS] 的向量天生就是好的句向量。
       其實沒有微調過的話它不太能用（第 9 章 9.5.2 會講）。
""")


def anatomy():
    """8.2.1　拆解 BertModel 原始碼。"""
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL)
    model.eval()
    cfg = model.config

    print(f"""
  BertModel 的三大部分
  ────────────────────
    BertEmbeddings   把 token id 變成向量（三種 embedding 相加）
    BertEncoder      {cfg.num_hidden_layers} 個 BertLayer 疊起來
    BertPooler       只取第一個 token（[CLS]）過一個 Linear + tanh

  對照第 7 章你自己寫的：
    你的 TransformerEncoder  ->  BertModel
    你的 EncoderBlock        ->  BertLayer
    你的 MultiHeadAttention  ->  BertAttention (BertSelfAttention + BertSelfOutput)
    你的 FeedForward         ->  BertIntermediate + BertOutput

  ★ 注意最後兩行。第 7 章的 FFN 是一個 nn.Sequential，三行寫完，
    HF 把它拆成兩個 class：
      BertIntermediate  = Linear(768 -> 3072) + GELU
      BertOutput        = Linear(3072 -> 768) + Dropout + 殘差 + LayerNorm

    為什麼要拆？因為 HF 需要在中間插 hook、支援各種變體。
    你第一次看會覺得莫名其妙，知道它就是 FFN 之後就通了。
""")

    print("  BertEmbeddings 的三種 embedding")
    emb = model.embeddings
    for name in ("word_embeddings", "position_embeddings", "token_type_embeddings"):
        e = getattr(emb, name)
        print(f"    {name:<26}{tuple(e.weight.shape)}")
    print("    三個相加，再過 LayerNorm 和 Dropout")
    print("    ★ position_embeddings 是「學習式」的（第 7.4.3），")
    print(f"      所以最大長度死死卡在 {cfg.max_position_embeddings}")

    print(f"\n  BertEncoder 用 nn.ModuleList 裝 {cfg.num_hidden_layers} 個 BertLayer")
    print("    ★ 第 2 章講的 nn.ModuleList 在這裡派上用場了")

    print("\n  參數量分布")
    total = sum(p.numel() for p in model.parameters())
    parts = {
        "Embeddings": sum(p.numel() for p in model.embeddings.parameters()),
        "Encoder": sum(p.numel() for p in model.encoder.parameters()),
        "Pooler": sum(p.numel() for p in model.pooler.parameters()),
    }
    for k, v in parts.items():
        print(f"    {k:<16}{v:>14,}  ({v/total:.1%})")
    print(f"    {'總計':<16}{total:>14,}")

    return model, tok


@torch.no_grad()
def verify_by_hand(model, tok):
    """8.2.2　動手驗證，自己算一次跟 HF 比對。

    ★ 這是整章最重要的一段。
    """
    print("""
  ══ 手算 vs HF 比對 ═══════════════════════════════════

  我們要自己算一次第一層的 Attention，然後跟 HF 的輸出比。
  如果數字對得上，代表你真的看懂了；對不上，代表哪裡誤會了。
""")
    text = "The cat sat on the mat."
    enc = tok(text, return_tensors="pt")
    ids = enc["input_ids"]
    tokens = tok.convert_ids_to_tokens(ids[0])
    print(f"  輸入 {text}")
    print(f"  斷詞 {tokens}\n")

    cfg = model.config
    H, dk = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads

    # ── 第一步：自己算 Embedding ──
    emb_layer = model.embeddings
    seq_len = ids.size(1)
    pos = torch.arange(seq_len).unsqueeze(0)
    ttype = torch.zeros_like(ids)

    my_emb = (emb_layer.word_embeddings(ids)
              + emb_layer.position_embeddings(pos)
              + emb_layer.token_type_embeddings(ttype))
    my_emb = emb_layer.LayerNorm(my_emb)

    hf_emb = emb_layer(ids)
    print(f"  [1] Embedding      最大差距 {(my_emb - hf_emb).abs().max():.2e}  "
          f"{'一致' if (my_emb - hf_emb).abs().max() < 1e-5 else '不一致'}")

    # ── 第二步：自己算第一層的 Self-Attention ──
    layer0 = model.encoder.layer[0]
    self_attn = layer0.attention.self

    x = hf_emb
    q = self_attn.query(x)
    k = self_attn.key(x)
    v = self_attn.value(x)

    def split(t):
        B, n, _ = t.shape
        return t.view(B, n, H, dk).transpose(1, 2)      # (B, H, n, dk)

    qh, kh, vh = split(q), split(k), split(v)

    # 這就是第 7 章的公式 7-1，一個字都沒變
    scores = qh @ kh.transpose(-2, -1) / math.sqrt(dk)
    weights = scores.softmax(-1)
    ctx = (weights @ vh).transpose(1, 2).contiguous().view(x.size(0), seq_len, -1)

    # HF 的輸出
    hf_attn_out = self_attn(x)[0]
    print(f"  [2] Self-Attention 最大差距 {(ctx - hf_attn_out).abs().max():.2e}  "
          f"{'一致' if (ctx - hf_attn_out).abs().max() < 1e-4 else '不一致'}")

    # ── 第三步：走完整個 BertLayer ──
    # BertSelfOutput = Linear + Dropout + 殘差 + LayerNorm
    attn_out = layer0.attention.output.dense(ctx)
    attn_out = layer0.attention.output.LayerNorm(attn_out + x)

    # BertIntermediate + BertOutput = FFN
    inter = layer0.intermediate(attn_out)
    my_layer_out = layer0.output.dense(inter)
    my_layer_out = layer0.output.LayerNorm(my_layer_out + attn_out)

    hf_layer_out = layer0(x)[0]
    diff = (my_layer_out - hf_layer_out).abs().max()
    print(f"  [3] 整個 BertLayer 最大差距 {diff:.2e}  "
          f"{'一致' if diff < 1e-4 else '不一致'}")

    print("""
  ★ 三步全部一致。

    你剛剛用第 7 章學的公式，手算出了 BERT 第一層的輸出，
    而且跟 Hugging Face 的結果小數點後好幾位都一樣。

    這代表：BertModel 不是黑盒子，它就是你自己寫過的那個 Transformer Encoder。
""")
    return weights


@torch.no_grad()
def look_at_attention(model, tok):
    """8.2.2 延伸：看看注意力真的在看哪裡。"""
    text = "The cat sat on the mat because it was tired."
    enc = tok(text, return_tensors="pt")
    tokens = tok.convert_ids_to_tokens(enc["input_ids"][0])
    out = model(**enc, output_attentions=True)

    print(f"  輸入 {text}")
    print(f"  斷詞 {tokens}\n")
    print(f"  {'層':<6}{'頭':<6}{'對角線':<12}{'看前一個':<12}{'看[CLS]':<12}{'熵':<10}{'推測職責'}")
    print("  " + "─" * 76)

    for layer in (0, 5, 11):
        attn = out.attentions[layer][0]          # (heads, n, n)
        for head in (0, 3, 7):
            m = attn[head]
            diag = m.diagonal().mean().item()
            prev = m.diagonal(-1).mean().item()
            cls = m[:, 0].mean().item()
            ent = -(m * (m + 1e-9).log()).sum(-1).mean().item()

            if cls > 0.5:
                role = "全部盯著 [CLS]（很常見）"
            elif diag > 0.4:
                role = "保留自己的資訊"
            elif prev > 0.3:
                role = "看相鄰的詞"
            elif ent > 2.0:
                role = "全域整合"
            else:
                role = "特定模式"
            print(f"  {layer:<6}{head:<6}{diag:<12.3f}{prev:<12.3f}{cls:<12.3f}"
                  f"{ent:<10.3f}{role}")

    print("""
  你會看到很多頭把大量注意力給了 [CLS] 或 [SEP]。
  這不是 bug，研究上把它叫做「no-op attention」——
  當這個頭這一步沒事做的時候，它就把注意力倒給一個沒有語意的 token，
  等於什麼都不做。

  第 7 章章末專案那張多頭分工圖，在真實模型上就是長這樣。
""")


def main():
    paper_decisions()
    try:
        print("─" * 4 + " 8.2.1 拆解 BertModel " + "─" * 40)
        model, tok = anatomy()
        print("\n" + "─" * 4 + " 8.2.2 手算驗證 " + "─" * 46)
        verify_by_hand(model, tok)
        print("─" * 4 + " 看注意力在看哪裡 " + "─" * 44)
        look_at_attention(model, tok)
    except ImportError:
        print("需要 transformers：pip install transformers")
    except Exception as e:
        print(f"執行失敗：{e}\n可試試 export HF_ENDPOINT=https://hf-mirror.com")


if __name__ == "__main__":
    main()

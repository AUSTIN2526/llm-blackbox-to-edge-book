"""
9.4　從編號到向量，Embedding

執行：
    python -m ch09_tokenizer_embedding.src.embedding
"""
import torch
import torch.nn as nn


def its_just_a_table():
    """9.4.1　Embedding 就是一張表。"""
    torch.manual_seed(0)
    vocab_size, dim = 10, 4
    emb = nn.Embedding(vocab_size, dim)

    print(f"  nn.Embedding({vocab_size}, {dim}) 的權重就是一張表")
    print(f"  形狀 {tuple(emb.weight.shape)}\n")
    print(f"  {'id':<6}{'向量'}")
    print("  " + "─" * 46)
    for i in range(vocab_size):
        print(f"  {i:<6}{emb.weight[i].detach().numpy().round(4)}")

    ids = torch.tensor([3, 7, 1])
    print(f"\n  查表 emb(tensor([3, 7, 1]))")
    print(f"{emb(ids).detach().numpy().round(4)}")

    print("""
  ★ Embedding 沒有做任何計算，它就是查表。

    emb(3) 等價於 emb.weight[3]

    這也代表它跟 one-hot 乘上矩陣是等價的：

        one_hot(3) @ W  ==  W[3]

    但直接查表快非常多（不用做那個 vocab_size 維的矩陣乘法），
    所以框架都實作成查表。
""")

    # 驗證等價性
    one_hot = torch.zeros(vocab_size)
    one_hot[3] = 1
    print(f"  驗證：one_hot(3) @ W  = {(one_hot @ emb.weight).detach().numpy().round(4)}")
    print(f"        emb(3)          = {emb(torch.tensor(3)).detach().numpy().round(4)}")


def its_learned():
    """9.4.2　這張表是學出來的。"""
    print("""
  一開始這張表是隨機的，完全沒有意義。

  訓練的時候，Embedding 的權重跟其他參數一樣會收到梯度、被更新。
  用什麼任務訓練，就會學到什麼樣的向量空間：

    Word2Vec  -> 用「預測上下文」訓練，學到的是靜態詞向量
    BERT      -> 用 MLM 訓練，學到的是上下文相關的表示
    GPT       -> 用「預測下一個字」訓練

  ★ 有趣的是，這些向量會自己浮現出語意結構。
    最有名的例子：

        vec("king") - vec("man") + vec("woman") ≈ vec("queen")

    沒有人教它性別和王室的關係，它自己從「這些詞出現在類似的脈絡裡」
    這件事推論出來的。
""")


def static_embedding_deadend():
    """9.4.3　靜態詞向量的死穴。"""
    print("""
  9.4.3　靜態詞向量的死穴

  Word2Vec、GloVe 這類靜態詞向量有一個根本問題：
  ★ 一個詞只有一個向量。

    「我去銀行存錢」    <- 金融機構
    「我坐在河的銀行上」<- 河岸（bank 的另一個意思）

    靜態詞向量只能給 "bank" 一個向量，硬是把兩個意思平均在一起。

  BERT 和 GPT 的做法完全不同：
  ★ 同一個詞在不同句子裡，會得到不同的向量。

    因為 Self-Attention 讓每個 token 都吸收了上下文的資訊。
    這叫「情境化詞向量（Contextualized Embedding）」。

  下面用真的模型驗證這件事。
""")


def prove_contextual():
    """用真的 BERT 證明同一個詞在不同句子裡向量不同。"""
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = AutoModel.from_pretrained("bert-base-uncased").eval()

    sentences = [
        ("I went to the bank to deposit money.", "bank"),
        ("The river bank was covered in flowers.", "bank"),
        ("The bank approved my loan application.", "bank"),
    ]

    vectors = []
    for text, target in sentences:
        enc = tok(text, return_tensors="pt")
        toks = tok.convert_ids_to_tokens(enc["input_ids"][0])
        idx = toks.index(target)
        with torch.no_grad():
            out = model(**enc)
        vectors.append(out.last_hidden_state[0, idx])

    def cos(a, b):
        return torch.cosine_similarity(a, b, dim=0).item()

    print(f"  三個句子裡的 'bank'：\n")
    for i, (text, _) in enumerate(sentences):
        print(f"    [{i}] {text}")

    print(f"\n  兩兩的餘弦相似度")
    print(f"    [0] 存錢 vs [2] 貸款（都是金融）  {cos(vectors[0], vectors[2]):.4f}")
    print(f"    [0] 存錢 vs [1] 河岸（不同意思）  {cos(vectors[0], vectors[1]):.4f}")
    print(f"    [1] 河岸 vs [2] 貸款（不同意思）  {cos(vectors[1], vectors[2]):.4f}")

    # 靜態層的對照
    static = model.embeddings.word_embeddings(tok(sentences[0][0], return_tensors="pt")["input_ids"])
    print(f"""
  ★ 兩個金融意思的相似度明顯高於跨意思的。

    這證明 BERT 給同一個詞在不同句子裡不同的向量。
    如果用 Word2Vec，三個都會是同一個向量，相似度全部是 1.0。

    這就是為什麼 2018 年之後，NLP 幾乎全面轉向預訓練模型。
""")


def embedding_cost():
    """Embedding 層有多大。"""
    print(f"  {'模型':<20}{'詞彙表':<14}{'維度':<10}{'Embedding 參數':<20}{'佔全模型'}")
    print("  " + "─" * 76)
    rows = [
        ("BERT-base", 30522, 768, 110_000_000),
        ("GPT-2", 50257, 768, 124_000_000),
        ("LLaMA-2-7B", 32000, 4096, 6_700_000_000),
        ("Qwen2-7B", 151936, 3584, 7_600_000_000),
    ]
    for name, v, d, total in rows:
        emb = v * d
        print(f"  {name:<20}{v:<14,}{d:<10}{emb:<20,}{emb/total:.1%}")

    print("""
  ★ 小模型的 Embedding 佔比很高（BERT 有 21%），
    大模型佔比就低了（LLaMA-7B 只有 2%）。

    這就是為什麼大模型可以放心把詞彙表做大——
    Qwen2 用了 15 萬的詞彙表，換來更好的多語言支援，
    代價只是總參數的 7%。

  另外注意 GPT-2 有 Weight Tying（第 8 章講過），
  輸出層跟 Embedding 共用，等於這 3800 萬參數用了兩次。
""")


def main():
    print("─" * 4 + " 9.4.1 Embedding 就是一張表 " + "─" * 34)
    its_just_a_table()
    print("\n" + "─" * 4 + " 9.4.2 這張表是學出來的 " + "─" * 38)
    its_learned()
    print("─" * 4 + " 9.4.3 靜態詞向量的死穴 " + "─" * 38)
    static_embedding_deadend()
    try:
        prove_contextual()
    except Exception as e:
        print(f"  （需要下載模型，跳過：{e}）")
    print("─" * 4 + " Embedding 層的成本 " + "─" * 42)
    embedding_cost()


if __name__ == "__main__":
    main()

"""
9.5　Embedding 的實務用法

★ 9.5.2「怎麼正確地取句向量」是這一章最實用的一節，
  也是最多人做錯的地方。

執行：
    python -m ch09_tokenizer_embedding.src.sentence_vector
"""
import torch
import torch.nn.functional as F


def how_to_compare():
    """9.5.1　怎麼比較兩個向量。"""
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([2.0, 4.0, 6.0])      # 方向一樣，長度是兩倍
    c = torch.tensor([-1.0, -2.0, -3.0])   # 方向相反

    print(f"  a = {a.tolist()}")
    print(f"  b = {b.tolist()}   （跟 a 同方向，長度兩倍）")
    print(f"  c = {c.tolist()}   （跟 a 反方向）\n")

    print(f"  {'方法':<24}{'a vs b':<16}{'a vs c':<16}{'特性'}")
    print("  " + "─" * 72)
    print(f"  {'點積':<24}{(a@b).item():<16.4f}{(a@c).item():<16.4f}受長度影響")
    print(f"  {'歐氏距離':<24}{(a-b).norm().item():<16.4f}{(a-c).norm().item():<16.4f}受長度影響，越小越像")
    print(f"  {'餘弦相似度':<24}{F.cosine_similarity(a,b,0).item():<16.4f}"
          f"{F.cosine_similarity(a,c,0).item():<16.4f}只看方向，範圍 [-1,1]")

    print("""
  ★ 語意比對幾乎都用餘弦相似度。

    因為向量的「長度」通常代表的是詞頻或強度，不是語意。
    我們在乎的是「方向」——也就是「這兩個東西講的是不是同一件事」。

  實務小技巧
    先把向量做 L2 正規化（除以自己的長度），之後點積就等於餘弦相似度。
    這樣可以直接用矩陣乘法一次算完所有相似度，快非常多。

        emb = F.normalize(emb, p=2, dim=-1)
        sims = query @ emb.T                 # 一次算完
""")


def pooling_methods():
    """9.5.2　怎麼正確地取句向量　←　★ 最多人做錯的地方。"""
    print("""
  問題
  ────
  BERT 吐出來的是 (batch, seq_len, hidden)，每個 token 一個向量。
  但我要的是「一整句話」的一個向量。怎麼取？

  四種做法
  ────────
  1. [CLS] pooling         直接拿第一個 token 的向量
  2. Mean pooling          所有 token 取平均
  3. Masked mean pooling   ★ 排除 padding 之後取平均
  4. Max pooling           每一維取最大值

  ★ 最常見的錯誤有兩個：
    (a) 直接用 [CLS]，但模型沒有針對句子相似度微調過
    (b) 用 mean pooling 但忘記排除 padding
""")


def demo_pooling():
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = AutoModel.from_pretrained("bert-base-uncased").eval()

    sentences = [
        "How do I fine-tune a language model?",
        "What is the process for adapting a pretrained model?",   # 意思很像
        "The weather is nice today.",                              # 完全無關
    ]

    enc = tok(sentences, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        out = model(**enc)
    hidden = out.last_hidden_state              # (B, n, d)
    mask = enc["attention_mask"]                # (B, n)

    # ── 四種 pooling ──
    cls_vec = hidden[:, 0]

    naive_mean = hidden.mean(dim=1)             # ✗ 沒排除 padding

    m = mask.unsqueeze(-1).float()
    masked_mean = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)    # ✓ 正確

    max_pool = hidden.masked_fill(m == 0, -1e9).max(dim=1).values

    def sim_report(name, vecs):
        v = F.normalize(vecs, p=2, dim=-1)
        s01 = (v[0] @ v[1]).item()
        s02 = (v[0] @ v[2]).item()
        gap = s01 - s02
        print(f"  {name:<28}{s01:<16.4f}{s02:<16.4f}{gap:+.4f}")

    print(f"  {'Pooling 方法':<28}{'相似句':<16}{'無關句':<16}{'差距（越大越好）'}")
    print("  " + "─" * 76)
    sim_report("[CLS]", cls_vec)
    sim_report("Mean（含 padding）✗", naive_mean)
    sim_report("Masked mean ✓", masked_mean)
    sim_report("Max pooling", max_pool)

    print("""
  觀察
  ────
  1. ★ [CLS] 的區分度通常最差。

     因為原始 BERT 的 [CLS] 是為了 NSP 任務訓練的，
     不是為了「句子相似度」。沒有針對性微調過，它不是好的句向量。

     這是實務上最常見的誤用。

  2. ★ Mean pooling 忘記排除 padding，會被稀釋。

     句子越短、padding 越多，失真越嚴重。
     這件事跟第 5 章 pack_padded_sequence 講的是同一個問題。

  3. Masked mean 是最穩定的通用做法。

  ★ 但真正的解法是：用專門訓練過的句向量模型。

    sentence-transformers 系列（例如 all-MiniLM-L6-v2、bge-base-zh）
    是用「相似句子的向量要靠近」這個目標訓練的，
    效果比任何 pooling 技巧都好得多。

        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        emb = model.encode(["句子一", "句子二"])
""")


def padding_impact():
    """量化「忘記排除 padding」的傷害有多大。"""
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = AutoModel.from_pretrained("bert-base-uncased").eval()

    text = "Hello world."
    print(f"  同一句話 \"{text}\"，用不同的 max_length 編碼\n")
    print(f"  {'max_length':<16}{'padding 比例':<18}{'跟無 padding 版本的相似度'}")
    print("  " + "─" * 62)

    base = None
    for max_len in [8, 16, 32, 64, 128]:
        enc = tok(text, padding="max_length", max_length=max_len,
                  truncation=True, return_tensors="pt")
        with torch.no_grad():
            h = model(**enc).last_hidden_state
        naive = h.mean(dim=1)[0]
        if base is None:
            base = naive
        pad_ratio = 1 - enc["attention_mask"].float().mean().item()
        sim = F.cosine_similarity(base, naive, dim=0).item()
        print(f"  {max_len:<16}{pad_ratio:<18.1%}{sim:.4f}")

    print("""
  ★ padding 越多，向量偏得越厲害。

    這代表同一句話，只因為你設了不同的 max_length，
    算出來的向量就不一樣。這在做向量檢索時是災難——
    建索引時用 max_length=128，查詢時用 max_length=32，
    結果完全對不上。

  正確的寫法（記起來）：

      m = attention_mask.unsqueeze(-1).float()
      sentence_vec = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
""")


def vector_db():
    """9.5.3　這就是向量資料庫在做的事。"""
    print("""
  9.5.3　這就是向量資料庫在做的事

  流程
  ────
    建索引階段
      1. 把所有文件切成適當大小的片段（chunking）
      2. 每個片段丟進 embedding 模型，得到一個向量
      3. 把向量存進資料庫，同時記住它對應哪個片段

    查詢階段
      4. 把使用者的問題也變成向量
      5. 找出跟問題向量最相似的 K 個片段
      6. 把這些片段當成上下文，跟問題一起餵給 LLM

  ★ 第 6 步就是 RAG（Retrieval-Augmented Generation）。

  為什麼需要 RAG？
    因為模型的知識停在訓練資料的截止日，而且它不知道你公司的內部文件。
    微調可以教它「怎麼說話」，但教不了它「不知道的事實」——
    那要靠檢索。第 12 章 12.1 會再提到這個判斷準則。

  常見的向量資料庫
    FAISS      Meta 出的，最快，適合單機
    Chroma     最容易上手
    Qdrant     功能完整，支援過濾
    pgvector   直接用 PostgreSQL，維運簡單

  ★ 但如果你的資料只有幾千筆，用 NumPy 就夠了。
    章末專案就是這樣做的——一個矩陣乘法解決全部。
""")


def main():
    print("─" * 4 + " 9.5.1 怎麼比較兩個向量 " + "─" * 38)
    how_to_compare()
    print("─" * 4 + " 9.5.2 怎麼正確地取句向量 " + "─" * 36)
    pooling_methods()
    try:
        demo_pooling()
        print("─" * 4 + " padding 的傷害有多大 " + "─" * 40)
        padding_impact()
    except Exception as e:
        print(f"  （需要下載模型，跳過：{e}）")
    print("─" * 4 + " 9.5.3 向量資料庫 " + "─" * 44)
    vector_db()


if __name__ == "__main__":
    main()

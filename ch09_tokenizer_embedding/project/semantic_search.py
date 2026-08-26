"""
第 9 章　章末專案：自製 Tokenizer + 迷你語意搜尋引擎
=====================================================

做什麼
------
tokenizer   訓練一個中文技術領域的 BPE tokenizer，並跟現成的比壓縮率
build       把一份小型知識庫轉成向量索引（正確地做 masked mean pooling）
search      用自然語言問問題，找出最相關的段落
compare     比較四種 pooling 方法在真實檢索任務上的差距
rag         把檢索結果組成 RAG prompt（示範，不呼叫 LLM）

為什麼值得做
------------
1. 這是一個完整的 RAG 前半段。第 12 章講「微調 vs 檢索」的時候會用到這個直覺。
2. `compare` 會用真實的檢索指標，讓你看到「用 [CLS] 當句向量」到底錯得多離譜。
3. 整個索引就是一個 NumPy 矩陣。幾千筆資料根本不需要向量資料庫。

執行
----
    python ch09_tokenizer_embedding/project/semantic_search.py tokenizer
    python ch09_tokenizer_embedding/project/semantic_search.py build
    python ch09_tokenizer_embedding/project/semantic_search.py search --q "怎麼微調大模型"
    python ch09_tokenizer_embedding/project/semantic_search.py compare
    python ch09_tokenizer_embedding/project/semantic_search.py rag --q "LoRA 是什麼"
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F

from common import get_device, set_seed

HERE = Path(__file__).parent
INDEX = HERE / "index.npz"
DOCS = HERE / "docs.json"
DEFAULT_MODEL = "bert-base-chinese"

# ── 迷你知識庫：就用這本書的內容 ──
KNOWLEDGE = [
    {"ch": 3, "text": "反向傳播的核心是鏈鎖法則，把損失對每一層參數的梯度一層一層往回推。loss.backward() 就是在做這件事。"},
    {"ch": 3, "text": "梯度下降的更新公式是 w = w - lr * grad。學習率太小訓練很慢，太大會讓 loss 震盪甚至變成 NaN。"},
    {"ch": 3, "text": "激活函數提供非線性。沒有它，堆一百層線性層還是等於一層線性層。ReLU 的導數是 1，梯度連乘時不會被吃掉。"},
    {"ch": 4, "text": "卷積核就是 n-gram 偵測器。kernel_size 等於 3 的 Conv1d，就是在偵測三個字的詞組。"},
    {"ch": 4, "text": "殘差連接 x = x + F(x) 讓梯度多了一條直達的路。沒有它，深層網路根本訓不起來。"},
    {"ch": 5, "text": "RNN 的隱藏狀態像一張便條紙，每讀一個字就更新一次。但記憶會被連乘稀釋，十步之後幾乎歸零。"},
    {"ch": 5, "text": "LSTM 用三道閘門管理記憶。C_t = f 乘 C 前一步 加上 i 乘 g，那個加號讓梯度可以直接流回去。"},
    {"ch": 5, "text": "pack_padded_sequence 讓 RNN 跳過 padding 的位置，避免句子摘要被補上去的零污染。"},
    {"ch": 6, "text": "Seq2Seq 的資訊瓶頸在於一個固定大小的向量裝不下一整句話。句子越長，失真越嚴重。"},
    {"ch": 6, "text": "Attention 的三個步驟是算分數、Softmax 正規化、加權平均 Value。Query 是你要查什麼，Key 是索引，Value 是內容。"},
    {"ch": 6, "text": "解碼策略包含 greedy、beam search 和 sampling。temperature 控制隨機程度，top_p 讓候選數量自動調整。"},
    {"ch": 7, "text": "Self-Attention 的公式是 softmax(QK 轉置 除以根號 dk) 乘 V。Q、K、V 全部來自同一句話。"},
    {"ch": 7, "text": "除以根號 dk 是為了避免點積的數值範圍太大，讓 Softmax 飽和成 one-hot，導致梯度消失。"},
    {"ch": 7, "text": "Multi-Head 不是把模型變胖，而是把維度切開。八個頭各分到八分之一的維度，總參數量完全一樣。"},
    {"ch": 7, "text": "位置編碼是必要的，因為 Self-Attention 是集合運算，本身完全不知道字的順序。"},
    {"ch": 7, "text": "FFN 佔了 Transformer 大約三分之二的參數量，模型記住的知識主要存在這裡。Attention 負責溝通，FFN 負責思考。"},
    {"ch": 7, "text": "Causal Mask 遮住未來的 token。忘記加的話，訓練 loss 會好得不像話但推論完全是垃圾。"},
    {"ch": 8, "text": "GPT-2 原始碼裡的 Conv1D 其實不是卷積，它就是一個權重轉置的線性層，命名非常誤導。"},
    {"ch": 8, "text": "KV Cache 把算過的 Key 和 Value 存起來，下一步只算新的 token，複雜度從平方降到線性。"},
    {"ch": 8, "text": "BERT 和 GPT 的根本差異只有一個 causal mask。雙向的 BERT 理解強但不能生成，單向的 GPT 能生成。"},
    {"ch": 9, "text": "BPE 的想法是把最常一起出現的相鄰符號黏起來，重複到達到目標詞彙表大小。"},
    {"ch": 9, "text": "LLM 算數學會出錯，一部分原因是數字被切得很奇怪。1234 可能被切成 12 和 34 兩個 token。"},
    {"ch": 9, "text": "取句向量時要用 masked mean pooling，把 padding 排除掉。直接用 CLS 通常效果很差。"},
    {"ch": 10, "text": "RMSNorm 把 LayerNorm 砍掉一半，不減平均值也不要 bias，速度更快而且效果差不多。"},
    {"ch": 10, "text": "GQA 讓多個 Query 頭共用同一組 Key 和 Value，可以把 KV Cache 的記憶體用量砍到八分之一。"},
    {"ch": 10, "text": "SwiGLU 把 FFN 拆成兩條路，一條當內容一條當閘門，相乘之後再投影回去。"},
    {"ch": 10, "text": "MoE 讓模型有很多專家但每次只啟動幾個，參數量變大但計算量不變。"},
    {"ch": 11, "text": "訓練大型語言模型分成三個階段：預訓練學會語言、SFT 學會回答格式、RLHF 學會什麼叫好。"},
    {"ch": 11, "text": "SFT 只能模仿標準答案，它從來沒有被告知什麼是不好的回答，所以需要 RLHF 來補。"},
    {"ch": 11, "text": "DPO 把強化學習整個拿掉，直接用偏好資料優化模型，省去訓練獎勵模型的步驟。"},
    {"ch": 12, "text": "LoRA 的核心假設是微調的改動是低秩的，所以可以用兩個瘦長的矩陣 A 和 B 來表示。"},
    {"ch": 12, "text": "LoRA 訓練時原本的權重完全凍住，只訓練 A 和 B。可訓練參數常常只有全部的萬分之幾。"},
    {"ch": 12, "text": "B 矩陣初始化成全零，讓 BA 一開始等於零，微調的起點跟原本的模型完全一樣。"},
    {"ch": 12, "text": "QLoRA 把底座模型量化成 4 bit，再掛 LoRA 上去，讓 24GB 的顯示卡也能微調 70B 模型。"},
    {"ch": 12, "text": "微調教不了模型不知道的知識，那要靠檢索。微調是在既有能力裡挑幾個方向放大或縮小。"},
]


# ─────────────────────────────────────────────────────────
# 向量化：★ 正確的做法在這裡
# ─────────────────────────────────────────────────────────
class Encoder:
    def __init__(self, model_name=DEFAULT_MODEL, pooling="masked_mean"):
        from transformers import AutoModel, AutoTokenizer

        self.device = get_device()
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.pooling = pooling
        self.name = model_name

    @torch.no_grad()
    def encode(self, texts, batch_size=16, max_length=128, normalize=True):
        if isinstance(texts, str):
            texts = [texts]

        vectors = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = self.tok(batch, padding=True, truncation=True,
                           max_length=max_length, return_tensors="pt").to(self.device)
            hidden = self.model(**enc).last_hidden_state          # (B, n, d)
            mask = enc["attention_mask"].unsqueeze(-1).float()    # (B, n, 1)

            if self.pooling == "cls":
                vec = hidden[:, 0]
            elif self.pooling == "mean":
                # ✗ 錯誤示範：沒有排除 padding
                vec = hidden.mean(dim=1)
            elif self.pooling == "max":
                vec = hidden.masked_fill(mask == 0, -1e9).max(dim=1).values
            else:
                # ✓ 正確做法：masked mean pooling
                vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

            if normalize:
                # L2 正規化之後，點積就等於餘弦相似度，
                # 可以直接用一次矩陣乘法算完所有相似度
                vec = F.normalize(vec, p=2, dim=-1)
            vectors.append(vec.cpu())

        return torch.cat(vectors).numpy()


# ─────────────────────────────────────────────────────────
# 指令
# ─────────────────────────────────────────────────────────
def cmd_tokenizer(args):
    """訓練並評估自己的 tokenizer。"""
    from ch09_tokenizer_embedding.src.train_tokenizer import (
        compare_with_pretrained, evaluate, train_with_tokenizers, when_to_train)

    print("=" * 70)
    print(" 第一部分　訓練自己的中文技術領域 Tokenizer")
    print("=" * 70)
    tok = train_with_tokenizers(args.vocab_size, out_dir=HERE / "my_tokenizer")
    print(f"  詞彙表大小 {tok.get_vocab_size()}")
    evaluate(tok, "自訓練（中文技術領域）")
    compare_with_pretrained()
    when_to_train()


def cmd_build(args):
    """建立向量索引。"""
    print("=" * 70)
    print(" 建立向量索引")
    print("=" * 70)

    enc = Encoder(args.model, pooling=args.pooling)
    texts = [d["text"] for d in KNOWLEDGE]

    print(f"  模型      {enc.name}")
    print(f"  pooling   {args.pooling}")
    print(f"  文件數    {len(texts)}")

    vecs = enc.encode(texts, max_length=args.max_length)
    print(f"  向量形狀  {vecs.shape}")

    np.savez(INDEX, vectors=vecs, pooling=args.pooling, model=args.model,
             max_length=args.max_length)
    DOCS.write_text(json.dumps(KNOWLEDGE, ensure_ascii=False, indent=2), encoding="utf-8")

    size_kb = vecs.nbytes / 1024
    print(f"\n  索引已存到 {INDEX.name}（{size_kb:.1f} KB）")
    print(f"""
  ★ 整個「向量資料庫」就是一個 {vecs.shape[0]}×{vecs.shape[1]} 的 NumPy 矩陣。

    幾千筆資料根本不需要專門的向量資料庫。
    查詢就是一次矩陣乘法：query @ vectors.T
    幾十萬筆以上再考慮 FAISS 或 Qdrant。
""")


def _load_index():
    if not INDEX.exists():
        raise SystemExit(f"找不到索引，請先執行：\n"
                         f"    python {Path(__file__).name} build")
    data = np.load(INDEX, allow_pickle=True)
    docs = json.loads(DOCS.read_text(encoding="utf-8"))
    return data, docs


def cmd_search(args):
    data, docs = _load_index()
    enc = Encoder(str(data["model"]), pooling=str(data["pooling"]))

    q_vec = enc.encode(args.q, max_length=int(data["max_length"]))[0]
    vectors = data["vectors"]

    # ★ 因為都做過 L2 正規化，點積就是餘弦相似度
    sims = vectors @ q_vec
    top = np.argsort(-sims)[:args.top_k]

    print(f"\n  問題：{args.q}\n")
    print(f"  {'排名':<6}{'相似度':<12}{'章':<6}{'內容'}")
    print("  " + "─" * 88)
    for rank, i in enumerate(top, 1):
        text = docs[i]["text"]
        preview = text[:56] + ("…" if len(text) > 56 else "")
        print(f"  {rank:<6}{sims[i]:<12.4f}{docs[i]['ch']:<6}{preview}")

    print(f"""
  ★ 查詢過程就三行：

      q = encode(question)          # 問題變向量
      sims = vectors @ q            # 一次矩陣乘法算完所有相似度
      top_k = argsort(-sims)[:k]    # 取最像的幾個

    這就是 9.5.3 說的「向量資料庫在做的事」。
""")


def cmd_compare(args):
    """★ 四種 pooling 在真實檢索任務上的差距。"""
    print("=" * 78)
    print(" 四種 pooling 方法的檢索效果比較")
    print("=" * 78)

    # 準備測試集：問題 -> 正確答案應該包含的關鍵字
    queries = [
        ("反向傳播是怎麼運作的", ["鏈鎖法則", "梯度"]),
        ("為什麼要用 LoRA 微調", ["低秩", "凍住"]),
        ("KV Cache 有什麼用", ["Key", "Value", "快取", "算過"]),
        ("Attention 的公式是什麼", ["softmax", "根號"]),
        ("怎麼正確取句向量", ["masked", "pooling", "padding"]),
        ("RNN 為什麼記不住東西", ["稀釋", "便條紙", "連乘"]),
    ]

    texts = [d["text"] for d in KNOWLEDGE]
    results = {}

    for pooling in ["cls", "mean", "masked_mean", "max"]:
        enc = Encoder(args.model, pooling=pooling)
        vecs = enc.encode(texts, max_length=args.max_length)

        hits_at_1, hits_at_3, mrr = 0, 0, 0.0
        for q, keywords in queries:
            q_vec = enc.encode(q, max_length=args.max_length)[0]
            order = np.argsort(-(vecs @ q_vec))

            # 判斷第幾名開始命中（文件包含任一關鍵字就算對）
            rank = None
            for r, idx in enumerate(order, 1):
                if any(k in texts[idx] for k in keywords):
                    rank = r
                    break
            if rank:
                hits_at_1 += (rank == 1)
                hits_at_3 += (rank <= 3)
                mrr += 1.0 / rank

        n = len(queries)
        results[pooling] = (hits_at_1 / n, hits_at_3 / n, mrr / n)

    print(f"\n  {'Pooling':<22}{'Hit@1':<12}{'Hit@3':<12}{'MRR':<12}{'評語'}")
    print("  " + "─" * 76)
    notes = {
        "cls": "✗ 沒微調過的 [CLS] 不是好句向量",
        "mean": "✗ 沒排除 padding，被稀釋",
        "masked_mean": "✓ 通用做法，最穩定",
        "max": "有時可以，但不穩定",
    }
    for p, (h1, h3, mrr) in results.items():
        print(f"  {p:<22}{h1:<12.1%}{h3:<12.1%}{mrr:<12.3f}{notes[p]}")

    print("""
  ★ 結論

    1. [CLS] 通常最差。原始 BERT 的 [CLS] 是為 NSP 訓練的，
       不是為了句子相似度。這是實務上最常見的誤用。

    2. mean pooling 忘記排除 padding 會被稀釋，句子越短越嚴重。

    3. masked mean 是最穩定的通用做法：

           m = attention_mask.unsqueeze(-1).float()
           vec = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)

    4. ★ 但真正的解法是用專門訓練的句向量模型：

           from sentence_transformers import SentenceTransformer
           model = SentenceTransformer("BAAI/bge-base-zh-v1.5")

       它是用「相似句子的向量要靠近」直接訓練的，
       效果比任何 pooling 技巧都好得多。
""")


def cmd_rag(args):
    """把檢索結果組成 RAG prompt。"""
    data, docs = _load_index()
    enc = Encoder(str(data["model"]), pooling=str(data["pooling"]))

    q_vec = enc.encode(args.q, max_length=int(data["max_length"]))[0]
    sims = data["vectors"] @ q_vec
    top = np.argsort(-sims)[:args.top_k]

    context = "\n".join(f"[{i+1}] {docs[idx]['text']}" for i, idx in enumerate(top))
    prompt = f"""請根據以下參考資料回答問題。如果資料裡沒有答案，就說你不知道，不要編造。

參考資料：
{context}

問題：{args.q}

回答："""

    print("=" * 78)
    print(" RAG Prompt（可以直接餵給任何 LLM）")
    print("=" * 78)
    print(prompt)
    print("=" * 78)
    print(f"""
  這就是 RAG 的完整流程：

    1. 問題變向量
    2. 從索引裡找出最相關的 {args.top_k} 段
    3. 把它們組成上下文，跟問題一起餵給 LLM

  ★ 為什麼需要 RAG 而不是微調？

    模型的知識停在訓練資料的截止日，而且它不知道你公司的內部文件。
    微調可以教它「怎麼說話」，但教不了它「不知道的事實」。

    第 12 章 12.5.2 會給你一個判斷準則：
      要改變風格、格式、語氣        -> 微調
      要讓它知道新的事實、內部資料  -> 檢索（RAG）
      兩個都要                      -> 兩個都做
""")


def main():
    ap = argparse.ArgumentParser(description="第 9 章章末專案：語意搜尋引擎")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_model_args(p):
        p.add_argument("--model", default=DEFAULT_MODEL)
        p.add_argument("--max-length", type=int, default=128)

    p = sub.add_parser("tokenizer", help="訓練自己的 tokenizer")
    p.add_argument("--vocab-size", type=int, default=800)
    p.set_defaults(func=cmd_tokenizer)

    p = sub.add_parser("build", help="建立向量索引")
    add_model_args(p)
    p.add_argument("--pooling", default="masked_mean",
                   choices=["cls", "mean", "masked_mean", "max"])
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("search", help="語意搜尋")
    p.add_argument("--q", required=True, help="你的問題")
    p.add_argument("--top-k", type=int, default=5)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("compare", help="比較四種 pooling")
    add_model_args(p)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("rag", help="組出 RAG prompt")
    p.add_argument("--q", required=True)
    p.add_argument("--top-k", type=int, default=3)
    p.set_defaults(func=cmd_rag)

    args = ap.parse_args()
    try:
        args.func(args)
    except ImportError as e:
        print(f"缺少套件：{e}\npip install transformers tokenizers")
    except Exception as e:
        print(f"執行失敗：{e}")
        print("如果是網路問題，可試試 export HF_ENDPOINT=https://hf-mirror.com")


if __name__ == "__main__":
    main()

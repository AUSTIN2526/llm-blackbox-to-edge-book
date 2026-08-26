"""
迷你中文情感資料集

刻意做得很小（幾百筆），目的是讓你在 CPU 上幾秒鐘就能跑完一次訓練，
把注意力放在模型結構上，而不是等它跑。

這裡也順便示範了「文字 -> 數字」的最陽春做法（用字元當 token）。
第 9 章會告訴你真正的 tokenizer 是怎麼做的。

執行：
    python -m ch04_cnn.src.data
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

PAD, UNK = "<pad>", "<unk>"

POSITIVE = [
    "這本書寫得真好", "終於有人講清楚了", "超級推薦給大家", "內容紮實又好讀",
    "看完收穫很多", "講解非常清楚", "物超所值的一本書", "作者很用心",
    "範例程式很實用", "讀起來很順", "解決了我的疑惑", "邏輯清楚易懂",
    "圖表做得很棒", "一看就懂", "值得買來收藏", "教學品質很高",
    "循序漸進不會太難", "終於看懂了原理", "比官方文件好懂太多", "強力推薦",
    "很喜歡這種寫法", "重點抓得很準", "省下我很多時間", "非常實用的內容",
    "作者講得很生動", "案例貼近實務", "排版舒服", "程式碼可以直接跑",
    "看了三遍還是覺得好", "這價格很划算", "厲害的整理", "初學者也能懂",
]

NEGATIVE = [
    "完全看不懂在寫什麼", "內容太雜亂了", "浪費時間", "講得很不清楚",
    "程式碼根本跑不起來", "錯字非常多", "太難了完全跟不上", "排版很糟糕",
    "沒有實際範例", "講一堆廢話", "不推薦購買", "圖片模糊看不清",
    "跳太快完全跟不上", "價格太貴了", "內容過時了", "翻譯得很爛",
    "只是把文件抄過來", "缺乏深度", "完全沒有幫助", "後悔買了",
    "解釋得很敷衍", "邏輯很跳", "看不出重點在哪", "範例太少了",
    "紙質很差", "錯誤百出", "根本沒校對", "讀起來很痛苦",
    "白花錢了", "跟預期差很多", "講得太淺", "越看越困惑",
]


def build_dataset():
    """回傳 (texts, labels)。1 = 正面，0 = 負面。"""
    texts = POSITIVE + NEGATIVE
    labels = [1] * len(POSITIVE) + [0] * len(NEGATIVE)
    return texts, labels


def build_vocab(texts, min_freq=1):
    """用字元當 token，建一張詞表。

    為什麼中文可以用字元當 token？因為中文的字本身就有意義，
    而且不用處理斷詞問題。這是最陽春但意外堪用的做法。

    真正的做法（BPE、WordPiece）在第 9 章。
    """
    from collections import Counter

    counter = Counter(ch for t in texts for ch in t)
    vocab = [PAD, UNK] + [ch for ch, n in counter.most_common() if n >= min_freq]

    stoi = {ch: i for i, ch in enumerate(vocab)}   # 第 2 章的字典推導式
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def encode(text, stoi, max_len=24):
    """文字 -> 數字。這就是 input_ids 的雛形。"""
    ids = [stoi.get(ch, stoi[UNK]) for ch in text[:max_len]]
    mask = [1] * len(ids)

    # padding：補到固定長度，這樣才能疊成一個矩陣
    pad_n = max_len - len(ids)
    ids += [stoi[PAD]] * pad_n
    mask += [0] * pad_n           # <- attention_mask 的雛形，第 9 章會再看到
    return ids, mask


def make_loaders(batch_size=8, max_len=24, val_ratio=0.25, seed=42):
    """做出 PyTorch 的 DataLoader。

    注意 DataLoader 底層就是第 2 章 2.4.4 的生成器，只是多做了
    shuffle、多執行緒、自動 collate。
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    texts, labels = build_dataset()
    stoi, itos = build_vocab(texts)

    encoded = [encode(t, stoi, max_len) for t in texts]
    X = torch.tensor([e[0] for e in encoded], dtype=torch.long)
    M = torch.tensor([e[1] for e in encoded], dtype=torch.long)
    y = torch.tensor(labels, dtype=torch.long)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(y), generator=g)
    X, M, y = X[perm], M[perm], y[perm]

    n_val = int(len(y) * val_ratio)
    train_ds = TensorDataset(X[n_val:], M[n_val:], y[n_val:])
    val_ds = TensorDataset(X[:n_val], M[:n_val], y[:n_val])

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size),
        stoi, itos,
    )


if __name__ == "__main__":
    texts, labels = build_dataset()
    stoi, itos = build_vocab(texts)

    print(f"資料筆數 {len(texts)}（正面 {sum(labels)}、負面 {len(labels) - sum(labels)}）")
    print(f"詞表大小 {len(stoi)}（含 <pad> 和 <unk>）\n")

    sample = texts[0]
    ids, mask = encode(sample, stoi, max_len=12)
    print(f"原文　　　 {sample}")
    print(f"input_ids  {ids}")
    print(f"mask　　　 {mask}")
    print(f"還原　　　 {''.join(itos[i] for i in ids if i != stoi[PAD])}")
    print("""
注意那個 mask。後面補的 0 是假的，不該被模型當真。
第 5 章的 pack_padded_sequence、第 7 章的 padding mask、
第 9 章的 attention_mask，講的都是同一件事。
""")

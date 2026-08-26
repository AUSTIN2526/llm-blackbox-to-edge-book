"""
迷你翻譯資料集：把數字序列翻成英文單字。

為什麼用這麼蠢的任務？因為
  1. CPU 上幾十秒就能訓練到接近 100%，你可以真的看到模型學會
  2. 對齊關係很明確（3 -> three），注意力熱力圖會非常漂亮
  3. 可以任意調整序列長度，方便驗證「資訊瓶頸」確實存在

執行：
    python -m ch06_seq2seq_attention.src.data
"""
import random

WORDS = ["zero", "one", "two", "three", "four",
         "five", "six", "seven", "eight", "nine"]

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIALS = [PAD, SOS, EOS, UNK]


def build_vocabs():
    """來源詞表（數字）與目標詞表（英文單字）。"""
    src_vocab = SPECIALS + [str(i) for i in range(10)]
    tgt_vocab = SPECIALS + WORDS
    src_stoi = {t: i for i, t in enumerate(src_vocab)}
    tgt_stoi = {t: i for i, t in enumerate(tgt_vocab)}
    tgt_itos = {i: t for t, i in tgt_stoi.items()}
    return src_stoi, tgt_stoi, tgt_itos


def make_pairs(n=3000, min_len=3, max_len=8, seed=42, reverse=False):
    """產生 (來源, 目標) 配對。

    reverse=True 會把目標順序反過來（3 1 4 -> four one three），
    用來測試模型有沒有真的學會對齊，而不是只會照順序背。
    """
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        L = rng.randint(min_len, max_len)
        digits = [rng.randint(0, 9) for _ in range(L)]
        src = [str(d) for d in digits]
        tgt = [WORDS[d] for d in digits]
        if reverse:
            tgt = tgt[::-1]
        pairs.append((src, tgt))
    return pairs


def encode_pair(src, tgt, src_stoi, tgt_stoi, max_src=10, max_tgt=12):
    """把一組配對變成數字。

    目標序列的格式是 <sos> w1 w2 ... <eos> <pad>...
    <sos> 告訴 Decoder「開始」，<eos> 告訴它「講完了」。
    """
    src_ids = [src_stoi.get(t, src_stoi[UNK]) for t in src[:max_src]]
    src_len = len(src_ids)
    src_ids += [src_stoi[PAD]] * (max_src - src_len)

    tgt_ids = [tgt_stoi[SOS]] + [tgt_stoi.get(t, tgt_stoi[UNK]) for t in tgt] + [tgt_stoi[EOS]]
    tgt_ids = tgt_ids[:max_tgt]
    tgt_len = len(tgt_ids)
    tgt_ids += [tgt_stoi[PAD]] * (max_tgt - tgt_len)

    return src_ids, src_len, tgt_ids, tgt_len


def make_loaders(batch_size=64, n=3000, max_len=8, reverse=False, seed=42):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    src_stoi, tgt_stoi, tgt_itos = build_vocabs()
    pairs = make_pairs(n, max_len=max_len, seed=seed, reverse=reverse)

    max_src, max_tgt = max_len + 2, max_len + 4
    rows = [encode_pair(s, t, src_stoi, tgt_stoi, max_src, max_tgt) for s, t in pairs]

    X = torch.tensor([r[0] for r in rows], dtype=torch.long)
    XL = torch.tensor([r[1] for r in rows], dtype=torch.long)
    Y = torch.tensor([r[2] for r in rows], dtype=torch.long)
    YL = torch.tensor([r[3] for r in rows], dtype=torch.long)

    n_val = int(len(X) * 0.1)
    train = TensorDataset(X[n_val:], XL[n_val:], Y[n_val:], YL[n_val:])
    val = TensorDataset(X[:n_val], XL[:n_val], Y[:n_val], YL[:n_val])

    meta = {"src_stoi": src_stoi, "tgt_stoi": tgt_stoi, "tgt_itos": tgt_itos,
            "max_src": max_src, "max_tgt": max_tgt}
    return (DataLoader(train, batch_size=batch_size, shuffle=True),
            DataLoader(val, batch_size=batch_size), meta)


if __name__ == "__main__":
    src_stoi, tgt_stoi, tgt_itos = build_vocabs()
    pairs = make_pairs(3)

    print(f"來源詞表 {len(src_stoi)}：{list(src_stoi)[:8]} ...")
    print(f"目標詞表 {len(tgt_stoi)}：{list(tgt_stoi)[:8]} ...\n")

    for s, t in pairs:
        si, sl, ti, tl = encode_pair(s, t, src_stoi, tgt_stoi)
        print(f"  {' '.join(s):<20} -> {' '.join(t)}")
        print(f"  src_ids {si}  (真實長度 {sl})")
        print(f"  tgt_ids {ti}  (真實長度 {tl})")
        print(f"  tgt 還原 {[tgt_itos[i] for i in ti[:tl]]}\n")

    print("""
注意目標序列的格式：<sos> ... <eos> <pad>...
  <sos> 是 Decoder 的起跑訊號
  <eos> 是「我講完了」，生成時看到它就停下來
  訓練時用 tgt[:-1] 當輸入、tgt[1:] 當標籤，這叫 teacher forcing
""")

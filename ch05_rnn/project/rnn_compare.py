"""
第 5 章　章末專案：RNN vs LSTM vs GRU 公平比較
================================================

做什麼
------
1. 用完全相同的資料、種子、超參數，訓練三種 RNN
2. 比較準確率、訓練時間、參數量
3. 額外做一個「長序列記憶測試」，讓你看到 RNN 真的記不住

為什麼值得做
------------
書裡說「先用 GRU」「純 RNN 沒人用了」，這個專案讓你自己驗證這些結論，
而不是背下來。第 3 個實驗（記憶測試）尤其重要，
它會直接示範 5.2.1 說的「連乘的詛咒」在真實訓練裡長什麼樣。

執行
----
    python ch05_rnn/project/rnn_compare.py
    python ch05_rnn/project/rnn_compare.py --epochs 60 --bidirectional
    python ch05_rnn/project/rnn_compare.py --memory-test
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn

from ch04_cnn.src.data import PAD, build_dataset, build_vocab, encode
from ch05_rnn.src.models import RNNClassifier
from common import get_device, set_seed

MAX_LEN = 24


# ─────────────────────────────────────────────────────────
# 資料（沿用第 4 章的迷你資料集，加上真實長度）
# ─────────────────────────────────────────────────────────
def make_data(seed=42, val_ratio=0.25):
    from torch.utils.data import DataLoader, TensorDataset

    texts, labels = build_dataset()
    stoi, itos = build_vocab(texts)

    ids_list, len_list = [], []
    for t in texts:
        ids, mask = encode(t, stoi, MAX_LEN)
        ids_list.append(ids)
        len_list.append(sum(mask))          # 真實長度，pack 要用

    X = torch.tensor(ids_list, dtype=torch.long)
    L = torch.tensor(len_list, dtype=torch.long)
    y = torch.tensor(labels, dtype=torch.long)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(y), generator=g)
    X, L, y = X[perm], L[perm], y[perm]

    n_val = int(len(y) * val_ratio)
    train = TensorDataset(X[n_val:], L[n_val:], y[n_val:])
    val = TensorDataset(X[:n_val], L[:n_val], y[:n_val])
    return (DataLoader(train, batch_size=8, shuffle=True),
            DataLoader(val, batch_size=8), stoi)


# ─────────────────────────────────────────────────────────
# 實驗一：三種 RNN 比較
# ─────────────────────────────────────────────────────────
def train_one(rnn_type, args, stoi, train_loader, val_loader, device):
    set_seed(args.seed)      # 每個模型都用同一個種子，公平比較

    model = RNNClassifier(
        vocab_size=len(stoi),
        embed_dim=args.embed_dim,
        hidden_size=args.hidden_size,
        rnn_type=rnn_type,
        num_layers=args.num_layers,
        bidirectional=args.bidirectional,
        dropout=args.dropout,
        pad_idx=stoi[PAD],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    t0 = time.perf_counter()
    best_acc = 0.0
    for epoch in range(args.epochs):
        model.train()
        for x, lens, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x, lens), y)
            loss.backward()
            # 訓練 RNN 的標準配備，防止梯度爆炸
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        correct, n = 0, 0
        with torch.no_grad():
            for x, lens, y in val_loader:
                x, y = x.to(device), y.to(device)
                correct += (model(x, lens).argmax(1) == y).sum().item()
                n += len(y)
        best_acc = max(best_acc, correct / n)

    elapsed = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())
    return {"acc": best_acc, "time": elapsed, "params": n_params, "model": model}


def compare_three(args):
    device = get_device()
    train_loader, val_loader, stoi = make_data(args.seed)

    print("=" * 68)
    print(" 實驗一　RNN vs LSTM vs GRU（相同資料、相同種子、相同超參數）")
    print("=" * 68)
    print(f"  裝置 {device} | epochs {args.epochs} | hidden {args.hidden_size} | "
          f"層數 {args.num_layers} | 雙向 {args.bidirectional}\n")
    print(f"  {'模型':<10}{'參數量':<14}{'最佳準確率':<14}{'訓練時間':<14}{'相對速度'}")
    print("  " + "─" * 62)

    results = {}
    for rnn_type in ["rnn", "gru", "lstm"]:
        r = train_one(rnn_type, args, stoi, train_loader, val_loader, device)
        results[rnn_type] = r
        base = results["rnn"]["time"]
        print(f"  {rnn_type.upper():<10}{r['params']:<14,}{r['acc']:<14.2%}"
              f"{r['time']:<14.2f}{r['time'] / base:.2f}x")

    print("""
  怎麼讀這張表
  ────────────
  這個資料集很小，準確率差異可能不明顯，那是正常的。
  重點看參數量和訓練時間：
    LSTM 參數是 RNN 的四倍，GRU 是三倍
    多出來的全部拿去做閘門

  在真實的大資料集上，你會看到 LSTM 和 GRU 明顯贏過 RNN，
  而 LSTM 和 GRU 之間往往差不到 1%。

  所以實務建議是：先用 GRU（快、參數少），不夠好再換 LSTM。
""")
    return results


# ─────────────────────────────────────────────────────────
# 實驗二：長序列記憶測試　←　這個最重要
# ─────────────────────────────────────────────────────────
def memory_test(args):
    """一個很乾淨的任務：序列的第一個 token 決定答案，其餘全是雜訊。

    模型必須把第一個 token 的資訊，一路帶到最後一步。
    序列越長，這件事越難。這正好直接檢驗 5.1.4 的「記憶被稀釋」。
    """
    device = get_device()

    print("=" * 68)
    print(" 實驗二　長序列記憶測試")
    print("=" * 68)
    print("""  任務設計
    序列的「第一個 token」決定答案（0 或 1），後面全部是隨機雜訊。
    模型必須把第一步的資訊一路帶到最後一步才答得對。
    亂猜的準確率是 50%。
""")

    def make_batch(n, seq_len, vocab=20, seed=0):
        g = torch.Generator().manual_seed(seed)
        x = torch.randint(2, vocab, (n, seq_len), generator=g)
        y = torch.randint(0, 2, (n,), generator=g)
        x[:, 0] = y                     # 第一個 token 就是答案
        return x, y

    print(f"  {'序列長度':<12}{'RNN':<12}{'GRU':<12}{'LSTM':<12}{'觀察'}")
    print("  " + "─" * 62)

    for seq_len in [5, 15, 30, 60]:
        accs = {}
        for rnn_type in ["rnn", "gru", "lstm"]:
            set_seed(args.seed)
            model = RNNClassifier(vocab_size=20, embed_dim=16, hidden_size=32,
                                  rnn_type=rnn_type, dropout=0.0).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=5e-3)
            crit = nn.CrossEntropyLoss()

            x_tr, y_tr = make_batch(512, seq_len, seed=1)
            x_te, y_te = make_batch(256, seq_len, seed=2)
            x_tr, y_tr = x_tr.to(device), y_tr.to(device)
            x_te, y_te = x_te.to(device), y_te.to(device)

            model.train()
            for _ in range(args.memory_epochs):
                for i in range(0, len(x_tr), 64):
                    opt.zero_grad()
                    loss = crit(model(x_tr[i:i + 64]), y_tr[i:i + 64])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

            model.eval()
            with torch.no_grad():
                accs[rnn_type] = (model(x_te).argmax(1) == y_te).float().mean().item()

        note = "都學得會" if min(accs.values()) > 0.9 else (
            "RNN 開始跟不上" if accs["rnn"] < 0.8 <= max(accs["gru"], accs["lstm"])
            else "都變吃力")
        print(f"  {seq_len:<12}{accs['rnn']:<12.1%}{accs['gru']:<12.1%}"
              f"{accs['lstm']:<12.1%}{note}")

    print("""
  這張表就是 5.2.1「連乘的詛咒」的實驗版本
  ────────────────────────────────────────
  序列短的時候三個都會。序列一長，RNN 的準確率就掉回 50%（等於亂猜），
  代表它完全記不住第一個 token 了。

  LSTM 和 GRU 因為有閘門和加法路徑，撐得比較久。

  ★ 但注意，它們也不是無敵。序列拉到幾百步，一樣會失效。
    真正解決這個問題的是第 6 章的 Attention 和第 7 章的 Transformer——
    它們不靠「傳遞」記憶，而是讓每個位置直接看到所有位置。
""")


def main():
    ap = argparse.ArgumentParser(description="第 5 章章末專案")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--memory-epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--embed-dim", type=int, default=64)
    ap.add_argument("--hidden-size", type=int, default=64)
    ap.add_argument("--num-layers", type=int, default=1)
    ap.add_argument("--bidirectional", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--memory-test", action="store_true", help="只跑記憶測試")
    args = ap.parse_args()

    if args.memory_test:
        memory_test(args)
        return

    compare_three(args)
    memory_test(args)

    print("""
=====================================================================
 5.4　RNN 家族在 NLP 的真實定位
=====================================================================

  5.4.1　壓垮它的不是準確率，是速度

  RNN 的致命問題不是效果，是那個 for 迴圈：
      要算 t=100，一定要先算完 t=99

  這代表它**完全無法平行化**。你有 8 張 A100 也沒用，
  時間軸上還是得一步一步走。

  Transformer 一次把整條序列丟進去算，
  同樣的資料量，訓練時間可能差幾十倍。在「規模就是一切」的年代，
  這是決定性的。

  5.4.2　那今天還需要學 RNN 嗎

  需要，理由有四個：
    1. 「記憶」這個概念是 KV Cache 的直覺來源（第 7、8 章）
    2. LSTM 的加法路徑 = 殘差連接，第 7 章會再看到
    3. 序列的 padding、mask、變長處理，Transformer 一模一樣要處理
    4. 邊緣裝置、超小模型、即時串流的場景，GRU 還是很好用

  下一章我們會看到，Attention 一開始就是為了補救 RNN 的健忘症才發明的。
  理解 RNN 的痛，你才會理解 Attention 為什麼是那個形狀。
""")


if __name__ == "__main__":
    main()

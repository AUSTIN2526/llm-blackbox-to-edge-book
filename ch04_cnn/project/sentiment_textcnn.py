"""
第 4 章　章末專案：TextCNN 中文情感分類器
============================================

做什麼
------
一個從資料到部署的完整小專案：
    train    訓練模型並存檔
    predict  載入模型，對任意句子做預測
    inspect  打開訓練好的卷積核，看它到底學到了什麼 n-gram

為什麼值得做
------------
1. 這是你第一個「完整的」深度學習專案，有訓練、驗證、存檔、推論
2. `inspect` 那個功能會讓你親眼看到「卷積核 = n-gram 偵測器」不是比喻
3. 這條 train/eval/save/load 流程，第 5、6、7、12 章會一直重複使用

執行
----
    python ch04_cnn/project/sentiment_textcnn.py train
    python ch04_cnn/project/sentiment_textcnn.py train --epochs 60 --plot
    python ch04_cnn/project/sentiment_textcnn.py predict --text "這本書寫得真好"
    python ch04_cnn/project/sentiment_textcnn.py inspect
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn

from ch04_cnn.src.data import PAD, UNK, build_dataset, build_vocab, encode, make_loaders
from ch04_cnn.src.textcnn import TextCNN
from common import get_device, set_seed

CKPT = Path(__file__).parent / "textcnn.pt"
MAX_LEN = 24


# ─────────────────────────────────────────────────────────
# 訓練
# ─────────────────────────────────────────────────────────
def evaluate(model, loader, criterion, device):
    """驗證。記得切 eval() 和 no_grad()，兩個都不能少。"""
    model.eval()                      # 關掉 Dropout
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():             # 不記計算圖，省記憶體
        for x, m, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += criterion(logits, y).item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def train(args):
    set_seed(args.seed)
    device = get_device()

    train_loader, val_loader, stoi, itos = make_loaders(
        batch_size=args.batch_size, max_len=MAX_LEN, seed=args.seed)

    model = TextCNN(
        vocab_size=len(stoi),
        embed_dim=args.embed_dim,
        kernel_sizes=tuple(args.kernel_sizes),
        num_filters=args.num_filters,
        dropout=args.dropout,
        pad_idx=stoi[PAD],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"裝置 {device} | 詞表 {len(stoi)} | 參數 {n_params:,}")
    print(f"kernel_sizes={args.kernel_sizes}  num_filters={args.num_filters}\n")
    print(f"{'epoch':<8}{'train loss':<14}{'val loss':<14}{'val acc':<10}")
    print("─" * 46)

    best_acc, history = 0.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()                 # 打開 Dropout
        total, n = 0.0, 0
        for x, m, y in train_loader:
            x, y = x.to(device), y.to(device)

            # 第 3 章那四步，一模一樣
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total += loss.item() * len(y)
            n += len(y)

        tr_loss = total / n
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        history.append((tr_loss, val_loss, val_acc))

        if epoch % max(1, args.epochs // 10) == 0 or epoch == 1:
            print(f"{epoch:<8}{tr_loss:<14.4f}{val_loss:<14.4f}{val_acc:<10.2%}")

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "stoi": stoi,
                "config": {
                    "vocab_size": len(stoi),
                    "embed_dim": args.embed_dim,
                    "kernel_sizes": list(args.kernel_sizes),
                    "num_filters": args.num_filters,
                    "dropout": args.dropout,
                    "max_len": MAX_LEN,
                },
            }, CKPT)

    print("─" * 46)
    print(f"最佳驗證準確率 {best_acc:.2%}，模型已存到 {CKPT.name}")

    if args.plot:
        _plot(history)

    print("""
訓練時該注意什麼
────────────────
1. train loss 一直降但 val loss 開始上升 -> 過擬合，加大 dropout 或減少 epoch
2. 兩個 loss 都不動                      -> lr 太小，或者資料/標籤對錯了
3. loss 變成 nan                          -> lr 太大（第 3 章的學習率實驗）

這個資料集只有六十幾筆，一定會過擬合，那是刻意的。
重點是讓你在幾秒內跑完整條流程，不是拿它去做產品。
""")


def _plot(history):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("（沒裝 matplotlib，跳過畫圖）")
        return

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot([h[0] for h in history], label="train")
    ax[0].plot([h[1] for h in history], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot([h[2] for h in history])
    ax[1].set_title("Val accuracy"); ax[1].set_xlabel("epoch")
    plt.tight_layout()
    out = Path(__file__).parent / "textcnn_curve.png"
    plt.savefig(out, dpi=120)
    print(f"訓練曲線已存到 {out}")


# ─────────────────────────────────────────────────────────
# 推論
# ─────────────────────────────────────────────────────────
def load_model(device):
    if not CKPT.exists():
        raise SystemExit(f"找不到 {CKPT}，請先執行：\n    python {Path(__file__).name} train")

    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = TextCNN(
        vocab_size=cfg["vocab_size"],
        embed_dim=cfg["embed_dim"],
        kernel_sizes=tuple(cfg["kernel_sizes"]),
        num_filters=cfg["num_filters"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt["stoi"], cfg


def predict(args):
    device = get_device()
    model, stoi, cfg = load_model(device)

    texts = [args.text] if args.text else [
        "這本書寫得真好", "完全看不懂在寫什麼", "範例程式很實用",
        "浪費時間", "初學者也能懂", "錯字非常多",
    ]

    print(f"{'預測':<8}{'信心':<10}{'句子'}")
    print("─" * 50)
    for t in texts:
        ids, _ = encode(t, stoi, cfg["max_len"])
        x = torch.tensor([ids], device=device)
        pred, probs = model.predict(x)
        label = "正面" if pred.item() == 1 else "負面"
        print(f"{label:<8}{probs.max().item():<10.2%}{t}")


# ─────────────────────────────────────────────────────────
# 解剖：卷積核到底學到了什麼
# ─────────────────────────────────────────────────────────
def inspect(args):
    """讓每個 filter 去掃過所有訓練句子，找出它最喜歡的 n-gram。

    這是這個專案最有趣的部分。
    你會看到某些 filter 專門對「不」「難」「浪費」這種詞有反應，
    另一些對「推薦」「清楚」「實用」有反應。

    這就是「卷積核 = n-gram 偵測器」的直接證據。
    """
    import torch.nn.functional as F

    device = get_device()
    model, stoi, cfg = load_model(device)
    texts, _ = build_dataset()

    print("每個卷積核最有反應的字詞（挑前 6 個 filter 展示）\n")

    for conv in model.convs:
        k = conv.kernel_size[0]
        print(f"── kernel_size = {k}（{k} 字詞組） " + "─" * 30)

        # 收集所有 (filter_id, ngram, 激活值)
        records = {}
        for text in texts:
            if len(text) < k:
                continue
            ids, _ = encode(text, stoi, cfg["max_len"])
            x = torch.tensor([ids], device=device)
            with torch.no_grad():
                emb = model.embedding(x).transpose(1, 2)
                h = F.relu(conv(emb))[0]        # (filters, positions)

            for f_id in range(h.size(0)):
                for pos in range(min(h.size(1), len(text) - k + 1)):
                    val = h[f_id, pos].item()
                    ngram = text[pos:pos + k]
                    if val > records.get((f_id, ngram), 0.0):
                        records[(f_id, ngram)] = val

        # 每個 filter 挑最強的三個 n-gram
        by_filter = {}
        for (f_id, ngram), val in records.items():
            by_filter.setdefault(f_id, []).append((val, ngram))

        for f_id in sorted(by_filter)[:6]:
            top = sorted(by_filter[f_id], reverse=True)[:3]
            shown = "  ".join(f"{g}({v:.2f})" for v, g in top)
            print(f"  filter {f_id:<3} -> {shown}")
        print()

    print("""
看到了嗎
────────
每個 filter 都自己長出了偏好。有的專門抓負面詞、有的抓正面詞。
沒有人告訴它「不」是負面的，它是從資料裡自己學出來的。

這正是 4.4.2 說的：卷積核就是 n-gram 偵測器。
而 Global Max Pooling 的意思是「這個詞組只要出現過，
不管在句子的第幾個位置，都算數」——對情感分類非常合理。

注意：這個資料集很小，所以有些 filter 學到的東西會有點隨機。
資料量夠大的時候，分工會清楚很多。
""")


def main():
    ap = argparse.ArgumentParser(description="TextCNN 中文情感分類器")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="訓練模型")
    p_train.add_argument("--epochs", type=int, default=40)
    p_train.add_argument("--batch-size", type=int, default=8)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--embed-dim", type=int, default=64)
    p_train.add_argument("--num-filters", type=int, default=32)
    p_train.add_argument("--kernel-sizes", type=int, nargs="+", default=[2, 3, 4])
    p_train.add_argument("--dropout", type=float, default=0.3)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--plot", action="store_true")
    p_train.set_defaults(func=train)

    p_pred = sub.add_parser("predict", help="預測")
    p_pred.add_argument("--text", type=str, default=None)
    p_pred.set_defaults(func=predict)

    p_ins = sub.add_parser("inspect", help="解剖卷積核學到什麼")
    p_ins.set_defaults(func=inspect)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

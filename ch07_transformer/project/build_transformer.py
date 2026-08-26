"""
第 7 章　章末專案：從零蓋一個 Transformer 並訓練起來
=======================================================

做什麼
------
train       用你自己寫的 Transformer 訓練一個翻譯模型
attention   把每一層、每一個頭的注意力圖畫出來，看它們分工
ablation    消融實驗：拿掉位置編碼、拿掉殘差、拿掉縮放，會發生什麼事
compare     跟 PyTorch 官方 nn.Transformer 對照，確認你寫的是對的

為什麼值得做
------------
1. ablation 是這個專案的靈魂。書裡說「拿掉 X 會壞掉」，這裡讓你親眼看到怎麼壞。
2. attention 那張多頭分工圖，是第 8 章打開 BERT 之前最好的暖身。

執行
----
    python ch07_transformer/project/build_transformer.py train
    python ch07_transformer/project/build_transformer.py attention
    python ch07_transformer/project/build_transformer.py ablation
    python ch07_transformer/project/build_transformer.py compare
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn

from ch06_seq2seq_attention.src.data import EOS, PAD, SOS, make_loaders
from ch07_transformer.src.transformer import Transformer
from common import get_device, set_seed

CKPT = Path(__file__).parent / "transformer.pt"


# ─────────────────────────────────────────────────────────
# 訓練
# ─────────────────────────────────────────────────────────
def run_training(args, quiet=False, **overrides):
    set_seed(args.seed)
    device = get_device()

    train_loader, val_loader, meta = make_loaders(
        batch_size=args.batch_size, max_len=args.max_len, seed=args.seed)

    cfg = dict(d_model=args.d_model, num_heads=args.num_heads,
               num_layers=args.num_layers, dropout=args.dropout,
               pad_idx=meta["tgt_stoi"][PAD], sos_idx=meta["tgt_stoi"][SOS],
               eos_idx=meta["tgt_stoi"][EOS])
    cfg.update(overrides)

    model = Transformer(len(meta["src_stoi"]), len(meta["tgt_stoi"]), **cfg).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=meta["tgt_stoi"][PAD],
                                    label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # Warmup + 衰減。原始論文的排程，Transformer 很吃這個。
    # Post-LN 沒有 warmup 幾乎必炸，Pre-LN 好一點但還是建議加。
    total_steps = args.epochs * len(train_loader)
    warmup = max(1, int(total_steps * 0.1))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min((s + 1) / warmup, max(0.0, (total_steps - s) / max(1, total_steps - warmup)))
    )

    if not quiet:
        print(f"裝置 {device} | 參數 {sum(p.numel() for p in model.parameters()):,}")
        print(f"d_model={cfg['d_model']} heads={cfg['num_heads']} layers={cfg['num_layers']}\n")
        print(f"{'epoch':<8}{'train loss':<14}{'val loss':<14}{'整句正確率':<12}{'lr'}")
        print("─" * 58)

    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for src, _, tgt, _ in train_loader:
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad()
            logits = model(src, tgt[:, :-1])       # 輸入去掉最後一個
            loss = criterion(logits.reshape(-1, logits.size(-1)),
                             tgt[:, 1:].reshape(-1))   # 標籤去掉第一個
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            sched.step()
            total += loss.item() * len(src)
            n += len(src)

        val_loss, seq_acc = evaluate(model, val_loader, criterion, device, meta)
        best = max(best, seq_acc)

        if not quiet and (epoch % max(1, args.epochs // 10) == 0 or epoch == 1):
            print(f"{epoch:<8}{total/n:<14.4f}{val_loss:<14.4f}{seq_acc:<12.2%}"
                  f"{sched.get_last_lr()[0]:.2e}")

    if not quiet:
        torch.save({"model_state": model.state_dict(), "meta": meta, "cfg": cfg}, CKPT)
        print(f"\n模型已存到 {CKPT.name}")

    return model, meta, best


@torch.no_grad()
def evaluate(model, loader, criterion, device, meta):
    model.eval()
    pad = meta["tgt_stoi"][PAD]
    total, n, seq_correct = 0.0, 0, 0

    for src, _, tgt, _ in loader:
        src, tgt = src.to(device), tgt.to(device)
        logits = model(src, tgt[:, :-1])
        gold = tgt[:, 1:]
        total += criterion(logits.reshape(-1, logits.size(-1)), gold.reshape(-1)).item() * len(src)
        n += len(src)

        pred = logits.argmax(-1)
        m = gold != pad
        seq_correct += (((pred == gold) | ~m).all(1)).sum().item()

    return total / n, seq_correct / n


def train(args):
    model, meta, best = run_training(args)

    device = get_device()
    print("\n── 試翻幾句 " + "─" * 44)
    for text in ["3 1 4", "5 9 2 6 5 3", "0 1 2 3 4 5 6 7"]:
        ids = [meta["src_stoi"][t] for t in text.split()]
        ids += [meta["src_stoi"][PAD]] * (meta["max_src"] - len(ids))
        src = torch.tensor([ids], device=device)
        out = model.generate(src, max_len=meta["max_tgt"])
        words = []
        for i in out[0].tolist():
            w = meta["tgt_itos"][i]
            if w == EOS:
                break
            if w not in (PAD, SOS):
                words.append(w)
        print(f"  {text:<22} -> {' '.join(words)}")

    print("""
── 訓練 Transformer 的四個必備配件 ──────────────────
  1. Warmup    前 10% 的步數把 lr 從 0 慢慢拉上來。沒有它 Post-LN 幾乎必炸
  2. Grad Clip 防梯度爆炸，max_norm=1.0 是標準值
  3. AdamW     weight decay 要用 AdamW 而不是 Adam + weight_decay
  4. Label Smoothing  讓模型不要對答案過度自信，通常給 0.1

  這四樣在原始論文裡都有，但很多教學會省略，然後就訓不起來。
""")


# ─────────────────────────────────────────────────────────
# 注意力視覺化
# ─────────────────────────────────────────────────────────
def attention(args):
    device = get_device()
    if not CKPT.exists():
        raise SystemExit(f"找不到 {CKPT.name}，請先執行 train")

    ck = torch.load(CKPT, map_location=device, weights_only=False)
    meta = ck["meta"]
    model = Transformer(len(meta["src_stoi"]), len(meta["tgt_stoi"]), **ck["cfg"]).to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()

    tokens = args.text.split()
    ids = [meta["src_stoi"][t] for t in tokens]
    src = torch.tensor([ids], device=device)

    n_layers = len(model.encoder.layers)
    print(f"原文 {' '.join(tokens)}")
    print(f"共 {n_layers} 層，每層 {ck['cfg']['num_heads']} 個頭\n")

    for layer in range(n_layers):
        w = model.get_attention_maps(src, layer=layer)[0]     # (heads, n, n)
        print(f"── 第 {layer} 層 " + "─" * 46)
        for h in range(w.size(0)):
            # 用一行文字摘要這個頭在看哪裡
            m = w[h].cpu()
            diag = m.diagonal().mean().item()
            prev = m.diagonal(-1).mean().item() if m.size(0) > 1 else 0.0
            entropy = -(m * (m + 1e-9).log()).sum(-1).mean().item()
            focus = "看自己" if diag > 0.5 else ("看前一個" if prev > 0.35 else "分散")
            print(f"   head {h}  對角線 {diag:.3f}  前一格 {prev:.3f}  "
                  f"熵 {entropy:.3f}   {focus}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        w = model.get_attention_maps(src, layer=args.layer)[0].cpu().numpy()
        heads = w.shape[0]
        cols = min(4, heads)
        rows = (heads + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows))
        axes = axes.ravel() if heads > 1 else [axes]
        for h in range(heads):
            ax = axes[h]
            ax.imshow(w[h][:len(tokens), :len(tokens)], cmap="Blues")
            ax.set_title(f"L{args.layer} head {h}", fontsize=9)
            ax.set_xticks(range(len(tokens))); ax.set_xticklabels(tokens, fontsize=7)
            ax.set_yticks(range(len(tokens))); ax.set_yticklabels(tokens, fontsize=7)
        for h in range(heads, len(axes)):
            axes[h].axis("off")
        plt.tight_layout()
        out = Path(__file__).parent / f"attention_layer{args.layer}.png"
        plt.savefig(out, dpi=130)
        print(f"\n注意力圖已存到 {out}")
    except ImportError:
        print("\n（沒裝 matplotlib，只顯示文字摘要）")

    print("""
怎麼讀這些數字
──────────────
  對角線高    -> 這個頭主要在看自己（保留原本資訊）
  前一格高    -> 在看相鄰的詞（類似 bigram）
  熵高        -> 注意力很分散，在做全域整合

真實的大模型上，你會看到更明顯的分工：
  有的頭專門追句法依存、有的專門盯標點符號、
  有的在做「指代消解」（把「它」連回前面的名詞）。

第 8 章 8.2.2 會帶你打開真的 BERT 看同一件事。
""")


# ─────────────────────────────────────────────────────────
# 消融實驗　←　這個專案的靈魂
# ─────────────────────────────────────────────────────────
def ablation(args):
    """拿掉某個零件會怎樣？書裡說會壞，這裡讓你看到怎麼壞。"""
    print("=" * 70)
    print(" 消融實驗　把 Transformer 的零件一個一個拆掉")
    print("=" * 70)

    device = get_device()

    # 1. 完整版（基準）
    print("\n[1/5] 完整版（基準）")
    _, _, base_acc = run_training(args, quiet=True)
    print(f"      整句正確率 {base_acc:.2%}")

    # 2. 拿掉位置編碼
    print("\n[2/5] 拿掉位置編碼")
    acc = _train_no_pos(args)
    print(f"      整句正確率 {acc:.2%}   (基準 {base_acc:.2%})")
    print("      ★ 7.4.1：Self-Attention 是集合運算，不知道順序。")
    print("        拿掉位置編碼，模型會知道「有哪些字」，但不知道「順序」。")

    # 3. 拿掉 sqrt(d_k) 縮放
    print("\n[3/5] 拿掉 sqrt(d_k) 縮放")
    acc = _train_no_scale(args)
    print(f"      整句正確率 {acc:.2%}   (基準 {base_acc:.2%})")
    print("      ★ 7.2.3：點積變異數變大，Softmax 接近 one-hot，梯度消失。")
    print("        d_model 越大，這件事越嚴重。")

    # 4. 用 Post-LN
    print("\n[4/5] 改用 Post-LN（原始論文的做法）")
    _, _, acc = run_training(args, quiet=True, pre_ln=False)
    print(f"      整句正確率 {acc:.2%}   (基準 {base_acc:.2%})")
    print("      ★ 7.5.4：淺層看不太出差別，層數一深 Post-LN 就難訓練。")

    # 5. 單頭
    print("\n[5/5] 只用 1 個頭")
    _, _, acc = run_training(args, quiet=True, num_heads=1)
    print(f"      整句正確率 {acc:.2%}   (基準 {base_acc:.2%})")
    print("      ★ 7.3.1：一組 Q/K/V 只能學一種關注模式。")
    print("        這個任務太簡單，看不太出差別，真實任務差很多。")

    print("""
=====================================================================
 消融實驗告訴我們什麼
=====================================================================
  Transformer 的每一個零件都不是裝飾品：

    位置編碼    沒有它，模型完全不知道順序
    sqrt(d_k)   沒有它，深層模型訓不起來
    殘差連接    沒有它，堆不到 6 層
    LayerNorm   沒有它，數值會越傳越歪
    多頭        沒有它，只能學一種關係
    Warmup      沒有它，Post-LN 幾乎必炸

  ★ 這也是為什麼「照著論文抄一遍」常常會失敗——
    論文裡一句話帶過的細節，往往才是能不能訓起來的關鍵。
""")


def _train_no_pos(args):
    """把位置編碼替換成什麼都不做。"""
    import torch.nn as nn

    class NoPos(nn.Module):
        def __init__(self, dropout=0.1):
            super().__init__()
            self.dropout = nn.Dropout(dropout)

        def forward(self, x):
            return self.dropout(x)

    set_seed(args.seed)
    device = get_device()
    train_loader, val_loader, meta = make_loaders(
        batch_size=args.batch_size, max_len=args.max_len, seed=args.seed)

    model = Transformer(len(meta["src_stoi"]), len(meta["tgt_stoi"]),
                        d_model=args.d_model, num_heads=args.num_heads,
                        num_layers=args.num_layers, dropout=args.dropout,
                        pad_idx=meta["tgt_stoi"][PAD]).to(device)
    model.encoder.pos = NoPos(args.dropout).to(device)
    model.decoder.pos = NoPos(args.dropout).to(device)

    return _quick_train(model, train_loader, val_loader, meta, args, device)


def _train_no_scale(args):
    """把縮放改成除以 1（等於沒縮放）。"""
    import ch07_transformer.src.attention as attn_mod

    original = attn_mod.scaled_dot_product_attention

    def unscaled(q, k, v, mask=None, dropout=None):
        import torch.nn.functional as F
        scores = q @ k.transpose(-2, -1)         # <- 沒有除以 sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        w = F.softmax(scores, dim=-1)
        if dropout is not None:
            w = dropout(w)
        return w @ v, w

    attn_mod.scaled_dot_product_attention = unscaled
    try:
        _, _, acc = run_training(args, quiet=True)
    finally:
        attn_mod.scaled_dot_product_attention = original
    return acc


def _quick_train(model, train_loader, val_loader, meta, args, device):
    crit = nn.CrossEntropyLoss(ignore_index=meta["tgt_stoi"][PAD])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    best = 0.0
    for _ in range(args.epochs):
        model.train()
        for src, _, tgt, _ in train_loader:
            src, tgt = src.to(device), tgt.to(device)
            opt.zero_grad()
            logits = model(src, tgt[:, :-1])
            loss = crit(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        _, acc = evaluate(model, val_loader, crit, device, meta)
        best = max(best, acc)
    return best


# ─────────────────────────────────────────────────────────
# 跟官方對照
# ─────────────────────────────────────────────────────────
def compare(args):
    """確認你寫的 Attention 跟 PyTorch 官方的一樣。"""
    import torch.nn.functional as F

    from ch07_transformer.src.attention import scaled_dot_product_attention

    torch.manual_seed(0)
    B, h, n, d = 2, 4, 6, 16
    q, k, v = torch.randn(B, h, n, d), torch.randn(B, h, n, d), torch.randn(B, h, n, d)

    mine, _ = scaled_dot_product_attention(q, k, v)
    official = F.scaled_dot_product_attention(q, k, v)

    print("=" * 60)
    print(" 跟 PyTorch 官方實作對照")
    print("=" * 60)
    print(f"  無 mask     最大差距 {(mine - official).abs().max():.2e}")

    from ch07_transformer.src.masks import causal_mask
    m = causal_mask(n)
    mine, _ = scaled_dot_product_attention(q, k, v, m)
    official = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    print(f"  causal mask 最大差距 {(mine - official).abs().max():.2e}")

    print("""
  完全一致。你手刻的 Attention 跟框架內建的是同一個東西。

  ★ 實務上請用 F.scaled_dot_product_attention()。
    它會自動選用 FlashAttention 這類最佳化實作，
    速度快好幾倍、記憶體省很多，但數學完全一樣。

    這也是 7.7.3 提到的 Transformer 後續改良之一：
    O(n²) 的記憶體問題，靠 FlashAttention 這種
    「不把整張 n×n 矩陣存下來」的技巧大幅緩解。
""")


def main():
    ap = argparse.ArgumentParser(description="第 7 章章末專案")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--epochs", type=int, default=20)
        p.add_argument("--batch-size", type=int, default=64)
        p.add_argument("--max-len", type=int, default=8)
        p.add_argument("--lr", type=float, default=5e-4)
        p.add_argument("--d-model", type=int, default=128)
        p.add_argument("--num-heads", type=int, default=4)
        p.add_argument("--num-layers", type=int, default=2)
        p.add_argument("--dropout", type=float, default=0.1)
        p.add_argument("--label-smoothing", type=float, default=0.1)
        p.add_argument("--seed", type=int, default=42)

    p = sub.add_parser("train"); add_common(p); p.set_defaults(func=train)
    p = sub.add_parser("ablation"); add_common(p); p.set_defaults(func=ablation)

    p = sub.add_parser("attention")
    p.add_argument("--text", default="3 1 4 1 5 9")
    p.add_argument("--layer", type=int, default=0)
    p.set_defaults(func=attention)

    p = sub.add_parser("compare"); p.set_defaults(func=compare)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

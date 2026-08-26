"""
第 6 章　章末專案：帶 Attention 的 Seq2Seq 翻譯器
====================================================

做什麼
------
train       訓練「數字 -> 英文」翻譯模型（有 / 沒有 Attention 都能練）
translate   翻譯任意輸入，支援五種解碼策略
attention   畫出注意力熱力圖，看模型翻譯每個字時在看原文的哪裡
ablation    對照實驗：有 Attention vs 沒有，在長句子上差多少

為什麼值得做
------------
1. `attention` 那個熱力圖是這一章最有價值的產出。
   你會看到一條漂亮的對角線 —— 模型真的學會了「翻到第 3 個字就去看原文第 3 個字」。
2. `ablation` 直接驗證 6.3.1 的資訊瓶頸：句子越長，沒有 Attention 的模型掉得越兇。

執行
----
    python ch06_seq2seq_attention/project/translator.py train
    python ch06_seq2seq_attention/project/translator.py train --no-attention
    python ch06_seq2seq_attention/project/translator.py translate --text "3 1 4 1 5"
    python ch06_seq2seq_attention/project/translator.py attention --text "3 1 4"
    python ch06_seq2seq_attention/project/translator.py ablation
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn

from ch06_seq2seq_attention.src.data import EOS, PAD, SOS, build_vocabs, make_loaders
from ch06_seq2seq_attention.src.decoding import beam_search, sample
from ch06_seq2seq_attention.src.seq2seq_attn import build
from common import get_device, set_seed

CKPT_DIR = Path(__file__).parent


def ckpt_path(use_attention: bool) -> Path:
    return CKPT_DIR / ("translator_attn.pt" if use_attention else "translator_plain.pt")


# ─────────────────────────────────────────────────────────
# 訓練
# ─────────────────────────────────────────────────────────
def run_training(use_attention, epochs, max_len, lr=1e-3, batch_size=64,
                 hidden=128, seed=42, quiet=False, save=True):
    set_seed(seed)
    device = get_device()

    train_loader, val_loader, meta = make_loaders(
        batch_size=batch_size, max_len=max_len, seed=seed)

    model = build(len(meta["src_stoi"]), len(meta["tgt_stoi"]),
                  hidden_size=hidden, use_attention=use_attention).to(device)

    pad_idx = meta["tgt_stoi"][PAD]
    # ignore_index：padding 的位置不算 loss。
    # 第 5 章的 padding_idx、這裡的 ignore_index，都是同一個精神：
    # 告訴模型哪些東西是假的，不要當真。
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    if not quiet:
        print(f"裝置 {device} | Attention {'有' if use_attention else '沒有'} | "
              f"參數 {sum(p.numel() for p in model.parameters()):,}\n")
        print(f"{'epoch':<8}{'train loss':<14}{'val loss':<14}{'逐字準確率':<12}{'整句正確率'}")
        print("─" * 62)

    best = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for src, src_len, tgt, tgt_len in train_loader:
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad()
            logits = model(src, tgt, teacher_forcing_ratio=0.5)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(src)
            n += len(src)

        val_loss, tok_acc, seq_acc = evaluate(model, val_loader, criterion, device, pad_idx)
        best = max(best, seq_acc)

        if not quiet and (epoch % max(1, epochs // 10) == 0 or epoch == 1):
            print(f"{epoch:<8}{total/n:<14.4f}{val_loss:<14.4f}"
                  f"{tok_acc:<12.2%}{seq_acc:.2%}")

    if save:
        torch.save({"model_state": model.state_dict(), "meta": meta,
                    "use_attention": use_attention, "hidden": hidden},
                   ckpt_path(use_attention))
        if not quiet:
            print(f"\n模型已存到 {ckpt_path(use_attention).name}")

    return model, meta, best


@torch.no_grad()
def evaluate(model, loader, criterion, device, pad_idx):
    """回傳 (val_loss, 逐字準確率, 整句正確率)。

    整句正確率才是真正有意義的指標——翻對 90% 的字但錯一個關鍵字，
    那句話還是壞的。
    """
    model.eval()
    total, n, tok_correct, tok_total, seq_correct = 0.0, 0, 0, 0, 0

    for src, src_len, tgt, tgt_len in loader:
        src, tgt = src.to(device), tgt.to(device)
        logits = model(src, tgt, teacher_forcing_ratio=0.0)   # 驗證時關掉 teacher forcing
        gold = tgt[:, 1:]
        total += criterion(logits.reshape(-1, logits.size(-1)), gold.reshape(-1)).item() * len(src)
        n += len(src)

        pred = logits.argmax(-1)
        mask = gold != pad_idx
        tok_correct += ((pred == gold) & mask).sum().item()
        tok_total += mask.sum().item()
        seq_correct += (((pred == gold) | ~mask).all(dim=1)).sum().item()

    return total / n, tok_correct / max(tok_total, 1), seq_correct / n


def train(args):
    run_training(not args.no_attention, args.epochs, args.max_len,
                 lr=args.lr, hidden=args.hidden, seed=args.seed)
    print("""
訓練時該注意什麼
────────────────
1. 逐字準確率高但整句正確率低 -> 通常是某個位置固定翻錯，去看熱力圖
2. teacher_forcing_ratio 設 1.0 -> 訓練 loss 很漂亮但推論很爛（exposure bias）
3. 記得 CrossEntropyLoss(ignore_index=pad) -> 不然模型會把力氣花在學怎麼吐 <pad>
""")


# ─────────────────────────────────────────────────────────
# 推論
# ─────────────────────────────────────────────────────────
def load(use_attention, device):
    path = ckpt_path(use_attention)
    if not path.exists():
        raise SystemExit(f"找不到 {path.name}，請先訓練：\n"
                         f"    python {Path(__file__).name} train"
                         f"{'' if use_attention else ' --no-attention'}")
    ck = torch.load(path, map_location=device, weights_only=False)
    meta = ck["meta"]
    model = build(len(meta["src_stoi"]), len(meta["tgt_stoi"]),
                  hidden_size=ck["hidden"], use_attention=ck["use_attention"]).to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()
    return model, meta


def encode_input(text, meta, device):
    tokens = text.split()
    ids = [meta["src_stoi"].get(t, meta["src_stoi"]["<unk>"]) for t in tokens]
    ids += [meta["src_stoi"][PAD]] * (meta["max_src"] - len(ids))
    return torch.tensor([ids[:meta["max_src"]]], device=device), tokens


def decode_output(ids, meta):
    words = []
    for i in ids:
        w = meta["tgt_itos"][int(i)]
        if w == EOS:
            break
        if w not in (PAD, SOS):
            words.append(w)
    return words


def translate(args):
    device = get_device()
    model, meta = load(not args.no_attention, device)
    src, tokens = encode_input(args.text, meta, device)

    print(f"原文　{' '.join(tokens)}\n")

    # 1. Greedy
    out = model.generate(src, max_len=meta["max_tgt"])
    print(f"{'Greedy':<28}{' '.join(decode_output(out[0], meta))}")

    # 2. Beam Search
    for bs in (3, 5):
        toks = beam_search(model, src, beam_size=bs, max_len=meta["max_tgt"],
                           sos=meta["tgt_stoi"][SOS], eos=meta["tgt_stoi"][EOS])
        print(f"{f'Beam Search (k={bs})':<28}{' '.join(decode_output(toks, meta))}")

    # 3. Sampling
    for T, p in [(0.7, 0.9), (1.3, 0.95)]:
        set_seed(args.seed)
        words = _sample_generate(model, src, meta, temperature=T, top_p=p, device=device)
        print(f"{f'Sampling (T={T}, p={p})':<28}{' '.join(words)}")

    print("""
解讀
────
這個任務答案唯一，所以 greedy 和 beam search 應該一樣，而且都對。
Sampling 溫度調高之後會開始亂講——這正是「創意」的代價。

翻譯、摘要、程式碼這種要求準確的任務，就用 greedy / beam。
聊天、寫作才用 sampling。
""")


@torch.no_grad()
def _sample_generate(model, src, meta, temperature=0.7, top_p=0.9, device="cpu"):
    has_attn = hasattr(model.decoder, "attention")
    if has_attn:
        enc_out, hidden = model.encoder(src)
        mask = (src != model.pad_idx).long()
    else:
        _, hidden = model.encoder(src)
        enc_out = mask = None

    token = torch.tensor([[meta["tgt_stoi"][SOS]]], device=device)
    generated, words = [], []

    for _ in range(meta["max_tgt"]):
        if has_attn:
            logits, hidden, _ = model.decoder.forward_step(token, hidden, enc_out, mask)
        else:
            logits, hidden = model.decoder.forward_step(token, hidden)

        nxt = sample(logits[0], temperature=temperature, top_p=top_p,
                     generated=generated, penalty=1.0)
        idx = int(nxt)
        if idx == meta["tgt_stoi"][EOS]:
            break
        generated.append(idx)
        words.append(meta["tgt_itos"][idx])
        token = torch.tensor([[idx]], device=device)

    return words


# ─────────────────────────────────────────────────────────
# 注意力熱力圖
# ─────────────────────────────────────────────────────────
def attention_map(args):
    device = get_device()
    model, meta = load(True, device)
    src, tokens = encode_input(args.text, meta, device)

    out, attn = model.generate(src, max_len=meta["max_tgt"], return_attention=True)
    words = decode_output(out[0], meta)
    n_tgt, n_src = len(words), len(tokens)
    weights = attn[0, :n_tgt, :n_src].cpu().numpy()

    # ── 文字版熱力圖，不需要 matplotlib ──
    print(f"\n原文  {' '.join(tokens)}")
    print(f"譯文  {' '.join(words)}\n")
    print("注意力權重（每一列加起來約等於 1，代表這一步的注意力分配）\n")

    header = "          " + "".join(f"{t:>8}" for t in tokens)
    print(header)
    print("          " + "─" * (8 * n_src))
    for i, w in enumerate(words):
        row = "".join(f"{weights[i, j]:>8.2f}" for j in range(n_src))
        star = "  <- 主要看第 %d 個字" % (weights[i].argmax() + 1)
        print(f"{w:<10}{row}{star}")

    # ── 圖形版 ──
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(max(4, n_src * 0.8), max(3, n_tgt * 0.6)))
        im = ax.imshow(weights, cmap="Blues", aspect="auto")
        ax.set_xticks(range(n_src)); ax.set_xticklabels(tokens)
        ax.set_yticks(range(n_tgt)); ax.set_yticklabels(words)
        ax.set_xlabel("source"); ax.set_ylabel("target")
        ax.set_title("Attention weights")
        for i in range(n_tgt):
            for j in range(n_src):
                ax.text(j, i, f"{weights[i, j]:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if weights[i, j] > 0.5 else "black")
        fig.colorbar(im)
        plt.tight_layout()
        out_path = CKPT_DIR / "attention_map.png"
        plt.savefig(out_path, dpi=130)
        print(f"\n熱力圖已存到 {out_path}")
    except ImportError:
        print("\n（沒裝 matplotlib，只顯示文字版）")

    print("""
怎麼讀這張圖
────────────
理想情況你會看到一條漂亮的**對角線**：
翻譯第 1 個字時看原文第 1 個字，第 2 個看第 2 個，以此類推。

這代表模型真的學會了「對齊」，而不是死背順序。

★ 這件事的意義很大。
  2014 年 Bahdanau 那篇論文最震撼的圖，就是這種對角線熱力圖——
  它證明了模型自己學會了翻譯裡的對齊關係，沒有人教它。

  到了第 7 章，這張圖會變成 n×n 的 Self-Attention 矩陣，
  而且每一層、每一個頭都有一張。第 8 章 8.2.2 會帶你打開 BERT 來看。
""")


# ─────────────────────────────────────────────────────────
# 對照實驗
# ─────────────────────────────────────────────────────────
def ablation(args):
    """6.3.1 說「一個向量裝不下一整句話」。用實驗證明。"""
    print("=" * 68)
    print(" 對照實驗　有 Attention vs 沒有 Attention，句子越長差越多")
    print("=" * 68)
    print("""  做法
    在不同的最大句長下，各訓練一組模型，比較「整句翻對」的比例。
    如果資訊瓶頸真的存在，沒有 Attention 的模型在長句上會明顯掉下去。
""")
    print(f"  {'最大句長':<12}{'沒有 Attention':<20}{'有 Attention':<20}{'差距'}")
    print("  " + "─" * 62)

    for max_len in args.lengths:
        accs = {}
        for use_attn in (False, True):
            _, _, acc = run_training(use_attn, args.epochs, max_len,
                                     seed=args.seed, quiet=True, save=False)
            accs[use_attn] = acc
        gap = accs[True] - accs[False]
        print(f"  {max_len:<12}{accs[False]:<20.2%}{accs[True]:<20.2%}{gap:+.1%}")

    print("""
  這張表就是 6.3.1 的實驗版本
  ────────────────────────────
  句子短的時候，一個 context vector 還裝得下，兩邊差不多。
  句子一長，沒有 Attention 的模型就開始掉，因為它必須把
  所有資訊擠進一個固定大小的向量。

  Attention 的解法不是「壓縮得更好」，而是**根本不壓縮**——
  把每個位置的表示全部留著，需要的時候再回頭看。

  6.5.1　Attention 帶來的三個改變
    1. 打破資訊瓶頸，長句子終於做得起來
    2. 可解釋性，注意力權重可以直接畫出來看
    3. 為 Transformer 鋪路 —— 既然 Attention 這麼好用，
       那能不能把 RNN 整個拿掉，只留 Attention？
       這就是下一章那篇論文的標題：Attention Is All You Need
""")


def main():
    ap = argparse.ArgumentParser(description="第 6 章章末專案：Seq2Seq 翻譯器")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--max-len", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-attention", action="store_true")
    p.set_defaults(func=train)

    p = sub.add_parser("translate")
    p.add_argument("--text", default="3 1 4 1 5")
    p.add_argument("--no-attention", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=translate)

    p = sub.add_parser("attention")
    p.add_argument("--text", default="3 1 4")
    p.set_defaults(func=attention_map)

    p = sub.add_parser("ablation")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--lengths", type=int, nargs="+", default=[4, 8, 14, 20])
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=ablation)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

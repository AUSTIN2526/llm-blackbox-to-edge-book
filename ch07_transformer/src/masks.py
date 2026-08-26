"""
7.6.2 ~ 7.6.3　三種 Mask 一次講清楚

這是 Transformer 最容易出錯、也最容易被略過的部分。

執行：
    python -m ch07_transformer.src.masks
"""
import torch


def causal_mask(seq_len, device=None):
    """7.6.2　Causal Mask（因果遮罩），又叫 look-ahead mask。

    用途：Decoder 訓練時，不准偷看未來。

    ★ 為什麼一定要遮？
      訓練時我們把整句話一次餵進去（這正是 Transformer 快的原因）。
      但生成任務的目標是「用前面的字預測下一個字」。
      如果不遮，模型在預測第 3 個字時就看得到第 3 個字本身，
      那它只要學會「照抄」就能拿到 100% 準確率，
      推論時完全不會生成。這叫 information leakage。

    回傳 (seq_len, seq_len) 的下三角矩陣，1 代表可以看。
    """
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))


def padding_mask(ids, pad_idx=0):
    """7.6.3　Padding Mask。

    用途：batch 裡補的那些 <pad> 不該被關注。

    這件事從第 4 章的 padding_idx、第 5 章的 pack_padded_sequence、
    第 6 章的 ignore_index 一路講到現在，都是同一個精神：
        ★ 告訴模型哪些東西是假的，不要當真。

    ids: (B, n)
    回傳 (B, 1, n)，可以廣播到 (B, n, n)
    """
    return (ids != pad_idx).unsqueeze(1)


def combined_mask(ids, pad_idx=0):
    """Decoder 要同時用兩種 mask，用 & 合併。"""
    B, n = ids.shape
    return padding_mask(ids, pad_idx) & causal_mask(n, ids.device)


def visualize(mask, title, row_labels=None, col_labels=None):
    """把 mask 印成看得懂的樣子。"""
    m = mask.squeeze()
    if m.dim() == 1:
        m = m.unsqueeze(0)
    n_rows, n_cols = m.shape

    print(f"\n  {title}")
    if col_labels:
        print("      " + "".join(f"{c:>4}" for c in col_labels))
    print("      " + "".join(f"{j:>4}" for j in range(n_cols)) if not col_labels else "")
    for i in range(n_rows):
        label = row_labels[i] if row_labels else str(i)
        row = "".join(f"{'  ■ ' if m[i, j] else '  · '}" for j in range(n_cols))
        print(f"  {label:<4}{row}")
    print("      ■ = 可以看　· = 遮住")


def explain_three_masks():
    print("""
  三種 Mask 整理
  ──────────────

  1. Padding Mask
     哪裡用：Encoder 和 Decoder 都要
     做什麼：讓 <pad> 不被關注
     形狀：  (B, 1, n) 廣播到 (B, n, n)

  2. Causal Mask（因果 / 未來遮罩）
     哪裡用：只有 Decoder 的第一層 Self-Attention
     做什麼：不准看未來
     形狀：  (n, n) 下三角

  3. Cross-Attention Mask
     哪裡用：Decoder 的第二層（Q 來自 Decoder、K/V 來自 Encoder）
     做什麼：遮住 Encoder 那邊的 padding
     ★ 注意：這裡**不需要** causal mask，因為原文是可以整句看的。
             要遮的只有原文的 padding。

  一張表記住
  ┌───────────────────┬──────────┬──────────┬──────────────┐
  │                   │ padding  │ causal   │ 誰的 padding │
  ├───────────────────┼──────────┼──────────┼──────────────┤
  │ Encoder Self-Attn │    要    │   不要   │ 原文         │
  │ Decoder Self-Attn │    要    │  ★ 要    │ 目標         │
  │ Decoder Cross-Attn│    要    │   不要   │ ★ 原文       │
  └───────────────────┴──────────┴──────────┴──────────────┘

  ★ 最常見的 bug 就是第三行搞錯，把目標的 padding mask 拿去遮原文。
    形狀剛好對得上（如果長度一樣），所以不會報錯，但結果全錯。
""")


def leakage_demo():
    """實驗證明沒有 causal mask 會發生什麼事。"""
    import torch.nn as nn
    from .attention import scaled_dot_product_attention

    torch.manual_seed(0)
    print("""
  實驗：讓模型做「預測下一個 token」，比較有沒有 causal mask 的差別。
        任務很簡單：輸出 = 輸入右移一格。
""")
    n, d = 8, 16
    vocab = 20

    class Tiny(nn.Module):
        def __init__(self, use_mask):
            super().__init__()
            self.use_mask = use_mask
            self.emb = nn.Embedding(vocab, d)
            self.q = nn.Linear(d, d)
            self.k = nn.Linear(d, d)
            self.v = nn.Linear(d, d)
            self.out = nn.Linear(d, vocab)

        def forward(self, x):
            h = self.emb(x)
            mask = causal_mask(x.size(1), x.device) if self.use_mask else None
            ctx, _ = scaled_dot_product_attention(self.q(h), self.k(h), self.v(h), mask)
            return self.out(ctx)

    data = torch.randint(0, vocab, (256, n + 1))
    x, y = data[:, :-1], data[:, 1:]

    print(f"  {'設定':<24}{'訓練 5 輪後的 loss':<24}{'狀況'}")
    print("  " + "─" * 66)

    for use_mask in (False, True):
        torch.manual_seed(0)
        model = Tiny(use_mask)
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        crit = nn.CrossEntropyLoss()
        for _ in range(300):
            opt.zero_grad()
            loss = crit(model(x).reshape(-1, vocab), y.reshape(-1))
            loss.backward()
            opt.step()

        label = "有 causal mask" if use_mask else "沒有 causal mask"
        note = ("正常，隨機資料學不起來是對的" if use_mask
                else "★ loss 掉到接近 0，因為它在照抄答案")
        print(f"  {label:<24}{loss.item():<24.4f}{note}")

    print("""
  資料是隨機的，理論上根本無從預測，loss 應該卡在 ln(20)≈3.0。
  沒有 causal mask 的那個卻掉到接近 0 —— 因為它直接看到答案了。

  ★ 這就是為什麼訓練 Decoder 時，causal mask 忘記加，
    你會看到「訓練 loss 好得不像話，但推論完全是垃圾」。
    這是實務上最經典的一個坑。
""")


def main():
    tokens = ["我", "愛", "寫", "程", "式", "<pad>", "<pad>"]
    ids = torch.tensor([[3, 4, 5, 6, 7, 0, 0]])

    print("─" * 4 + " 7.6.2 Causal Mask " + "─" * 42)
    visualize(causal_mask(6), "6×6 下三角：第 i 列只能看到前 i 格")

    print("\n" + "─" * 4 + " 7.6.3 Padding Mask " + "─" * 41)
    visualize(padding_mask(ids), "後兩格是 <pad>，遮掉", ["mask"], tokens)

    print("\n" + "─" * 4 + " 兩者合併（Decoder 用） " + "─" * 36)
    visualize(combined_mask(ids), "既不能看未來，也不能看 padding",
              tokens, tokens)

    print("\n" + "─" * 4 + " 三種 Mask 整理 " + "─" * 44)
    explain_three_masks()

    print("─" * 4 + " 沒有 causal mask 會怎樣 " + "─" * 36)
    leakage_demo()


if __name__ == "__main__":
    main()

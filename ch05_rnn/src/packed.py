"""
5.3.3　變長序列與 pack_padded_sequence

問題：一個 batch 裡有 5 個字的句子，也有 30 個字的。
      要疊成矩陣就得補 <pad>，但那些 pad 不該影響結果。

執行：
    python -m ch05_rnn.src.packed
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def show_the_problem():
    """先看不處理 padding 會發生什麼事。"""
    torch.manual_seed(0)
    hid = 4
    rnn = nn.RNN(hid, hid, batch_first=True)

    # 一句真的只有 3 步，其他是補的 0
    real = torch.randn(1, 3, hid)
    padded = torch.cat([real, torch.zeros(1, 5, hid)], dim=1)   # 補到 8 步

    out_real, h_real = rnn(real)
    out_pad, h_pad = rnn(padded)

    print(f"  只餵真實的 3 步，最後 h = {h_real[0, 0].detach().numpy().round(4)}")
    print(f"  餵補到 8 步的版本，h = {h_pad[0, 0].detach().numpy().round(4)}")
    print(f"  差距 {(h_real - h_pad).abs().max():.4f}")

    print("""
  雖然補的是 0，但 RNN 還是會照公式算 h = tanh(0*Wx + h*Wh + b)，
  隱藏狀態繼續被 Wh 和 tanh 搓揉了五次。

  結果就是：模型拿到的「句子摘要」其實是「句子摘要再被搓五次」。
  句子越短、補得越多，失真越嚴重。
""")


def the_solution():
    """pack_padded_sequence 的解法。"""
    torch.manual_seed(0)
    hid = 4
    rnn = nn.RNN(hid, hid, batch_first=True)

    # 三句話，長度分別是 5、3、2
    lengths = torch.tensor([5, 3, 2])
    x = torch.zeros(3, 5, hid)
    for i, L in enumerate(lengths):
        x[i, :L] = torch.randn(L, hid)

    print(f"  輸入形狀 {tuple(x.shape)}，實際長度 {lengths.tolist()}\n")

    # ── 錯誤做法：直接餵 ──
    out_wrong, h_wrong = rnn(x)

    # ── 正確做法 ──
    packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
    out_packed, h_right = rnn(packed)
    out_right, _ = pad_packed_sequence(out_packed, batch_first=True)

    print("  pack 之後的內部結構：")
    print(f"    data 形狀 {tuple(packed.data.shape)}  <- 只有 {lengths.sum().item()} 個真實 token")
    print(f"    batch_sizes {packed.batch_sizes.tolist()}")
    print("    意思是：第 1 步有 3 句要算、第 2 步 3 句、第 3 步 2 句、第 4、5 步各 1 句")
    print("    RNN 就只在這些位置上算，完全跳過 padding\n")

    print(f"  {'句子':<8}{'長度':<8}{'錯誤做法的 h':<28}{'正確做法的 h'}")
    print("  " + "─" * 72)
    for i, L in enumerate(lengths):
        w = h_wrong[0, i].detach().numpy().round(3)
        r = h_right[0, i].detach().numpy().round(3)
        print(f"  第{i+1}句{'':<4}{L.item():<8}{str(w):<28}{str(r)}")

    print("""
  第 1 句長度剛好是 5（沒有 padding），兩邊一樣。
  第 2、3 句有 padding，兩邊就不一樣了 —— 錯誤做法拿到的是被污染的摘要。

  三個使用重點
  ────────────
  1. enforce_sorted=False  讓你不用自己按長度排序，PyTorch 會處理
  2. lengths 必須放在 CPU 上，即使 x 在 GPU 上也一樣
  3. 要取「最後一個真實時間步的輸出」，用回傳的 h，不要用 out[:, -1]
     因為 out[:, -1] 是 padding 位置，那裡是 0
""")


def alternative_masking():
    """另一種做法：自己用 mask 取出正確位置。

    Transformer 時代之後，這種做法反而更常見，
    因為 attention mask 本來就是這個形狀。
    """
    torch.manual_seed(0)
    hid = 4
    rnn = nn.RNN(hid, hid, batch_first=True)

    lengths = torch.tensor([5, 3, 2])
    x = torch.zeros(3, 5, hid)
    for i, L in enumerate(lengths):
        x[i, :L] = torch.randn(L, hid)

    out, _ = rnn(x)

    # 用 gather 取出每一句最後一個真實位置的輸出
    idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, out.size(2))
    last = out.gather(1, idx).squeeze(1)

    print("  用 gather 取最後一個真實位置：")
    print(f"    形狀 {tuple(last.shape)}")
    print("""
  另外，做 mean pooling 的時候也一定要考慮 mask：

      # 錯誤：把 padding 的 0 也算進平均
      sent_vec = out.mean(dim=1)

      # 正確：只對真實 token 平均
      mask = (torch.arange(out.size(1))[None, :] < lengths[:, None]).float()
      sent_vec = (out * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)

  第 9 章 9.5.2「怎麼正確地取句向量」會再講一次這件事，
  因為那是用 BERT 取 embedding 時最常見的錯誤。
""")


def main():
    print("─" * 4 + " 不處理 padding 會怎樣 " + "─" * 36)
    show_the_problem()
    print("─" * 4 + " pack_padded_sequence " + "─" * 38)
    the_solution()
    print("─" * 4 + " 另一種做法：mask " + "─" * 40)
    alternative_masking()


if __name__ == "__main__":
    main()

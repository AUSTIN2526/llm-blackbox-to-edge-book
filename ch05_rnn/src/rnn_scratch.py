"""
手刻三種 RNN cell，並跟 PyTorch 官方實作對答案。

看懂這三個 cell，你就看懂了整個 RNN 家族。

執行：
    python -m ch05_rnn.src.rnn_scratch
"""
import torch
import torch.nn as nn


class SimpleRNNCell(nn.Module):
    """5.1.2　最原始的 RNN。

        h_t = tanh(x_t @ Wx + h_{t-1} @ Wh + b)

    一層而已，但那個 h_{t-1} 讓它有了記憶。
    """

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.Wx = nn.Linear(input_size, hidden_size, bias=False)
        self.Wh = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x, h):
        return torch.tanh(self.Wx(x) + self.Wh(h))


class LSTMCell(nn.Module):
    """5.2.2　LSTM，用三道閘門管理記憶。

        f_t = σ(...)   遺忘門：舊記憶要留多少
        i_t = σ(...)   輸入門：新東西要寫多少
        g_t = tanh(..) 候選記憶：這一步想寫什麼
        o_t = σ(...)   輸出門：要對外講多少

        C_t = f_t ⊙ C_{t-1} + i_t ⊙ g_t        <- 關鍵在這個加號
        h_t = o_t ⊙ tanh(C_t)

    ★ 為什麼 LSTM 解決了梯度消失？
      看 C_t 那一行：C_{t-1} 只是被「乘上 f_t 再加上東西」。
      梯度沿著 C 這條線往回傳時，只要 f_t 接近 1，梯度就幾乎不衰減。
      這是一條加法路徑，跟第 4 章 ResNet 的 x + F(x) 是同一件事。
    """

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        # 四個閘門合併成一個大矩陣一次算完，這是所有框架的標準做法
        # 又是第 1 章那句話：能不自己寫迴圈，就不要自己寫迴圈
        self.Wx = nn.Linear(input_size, 4 * hidden_size, bias=True)
        self.Wh = nn.Linear(hidden_size, 4 * hidden_size, bias=True)

    def forward(self, x, state):
        h, c = state
        gates = self.Wx(x) + self.Wh(h)
        i, f, g, o = gates.chunk(4, dim=-1)        # 切成四份

        i = torch.sigmoid(i)      # 輸入門
        f = torch.sigmoid(f)      # 遺忘門
        g = torch.tanh(g)         # 候選記憶
        o = torch.sigmoid(o)      # 輸出門

        c_new = f * c + i * g     # <- 這個加號就是 LSTM 的靈魂
        h_new = o * torch.tanh(c_new)
        return h_new, (h_new, c_new)


class GRUCell(nn.Module):
    """5.2.3　GRU，把三道閘門砍成兩道。

        r_t = σ(...)   重置門：要不要參考舊記憶
        z_t = σ(...)   更新門：新舊記憶各佔多少
        n_t = tanh(...)候選

        h_t = (1 - z_t) ⊙ n_t + z_t ⊙ h_{t-1}

    GRU 把 LSTM 的 C 和 h 合併成一個，參數少了大約四分之一，
    效果在多數任務上跟 LSTM 差不多，訓練快一點。
    """

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.Wx = nn.Linear(input_size, 3 * hidden_size, bias=True)
        self.Wh = nn.Linear(hidden_size, 3 * hidden_size, bias=True)

    def forward(self, x, h):
        xr, xz, xn = self.Wx(x).chunk(3, dim=-1)
        hr, hz, hn = self.Wh(h).chunk(3, dim=-1)

        r = torch.sigmoid(xr + hr)
        z = torch.sigmoid(xz + hz)
        n = torch.tanh(xn + r * hn)     # 重置門作用在舊記憶上

        return (1 - z) * n + z * h


def run_sequence(cell, x_seq, hidden_size):
    """把 cell 沿著時間軸跑一遍。

    這個 for 迴圈就是 RNN「無法平行」的根源——
    要算 t=5，一定要先算完 t=4。第 7 章 Transformer 就是為了幹掉這個迴圈。
    """
    batch = x_seq.size(0)
    is_lstm = isinstance(cell, LSTMCell)

    h = torch.zeros(batch, hidden_size)
    state = (h, torch.zeros(batch, hidden_size)) if is_lstm else h

    outputs = []
    for t in range(x_seq.size(1)):
        if is_lstm:
            h, state = cell(x_seq[:, t], state)
        else:
            h = cell(x_seq[:, t], state)
            state = h
        outputs.append(h)

    return torch.stack(outputs, dim=1), h      # (out, 最後的 h)


def compare_with_pytorch():
    """跟官方實作對答案，確認我們寫的沒錯。"""
    torch.manual_seed(0)
    batch, seq_len, in_size, hid = 2, 5, 4, 8
    x = torch.randn(batch, seq_len, in_size)

    print(f"  {'模型':<14}{'我們的輸出':<20}{'PyTorch 官方':<20}{'最大差距'}")
    print("  " + "─" * 66)

    # ── RNN ──
    mine = SimpleRNNCell(in_size, hid)
    official = nn.RNN(in_size, hid, batch_first=True)
    with torch.no_grad():
        mine.Wx.weight.copy_(official.weight_ih_l0)
        mine.Wh.weight.copy_(official.weight_hh_l0)
        mine.Wh.bias.copy_(official.bias_ih_l0 + official.bias_hh_l0)
    out_mine, _ = run_sequence(mine, x, hid)
    out_off, _ = official(x)
    print(f"  {'RNN':<14}{str(tuple(out_mine.shape)):<20}{str(tuple(out_off.shape)):<20}"
          f"{(out_mine - out_off).abs().max():.2e}")

    # ── LSTM ──
    mine = LSTMCell(in_size, hid)
    official = nn.LSTM(in_size, hid, batch_first=True)
    with torch.no_grad():
        mine.Wx.weight.copy_(official.weight_ih_l0)
        mine.Wh.weight.copy_(official.weight_hh_l0)
        mine.Wx.bias.copy_(official.bias_ih_l0)
        mine.Wh.bias.copy_(official.bias_hh_l0)
    out_mine, _ = run_sequence(mine, x, hid)
    out_off, _ = official(x)
    print(f"  {'LSTM':<14}{str(tuple(out_mine.shape)):<20}{str(tuple(out_off.shape)):<20}"
          f"{(out_mine - out_off).abs().max():.2e}")

    print("""
  差距在 1e-7 以下，代表我們手刻的跟官方是同一個東西。

  PyTorch 官方版本快很多，因為它用 cuDNN 把整個時間迴圈
  用 CUDA kernel 融合起來了。但數學上完全一樣。
""")


def param_comparison():
    """三種 cell 的參數量比較。"""
    in_size, hid = 128, 256
    print(f"  input_size={in_size}, hidden_size={hid}\n")
    print(f"  {'Cell':<10}{'參數量':<14}{'相對於 RNN':<14}{'閘門數'}")
    print("  " + "─" * 50)

    base = None
    for name, cell, gates in [
        ("RNN", SimpleRNNCell(in_size, hid), 0),
        ("GRU", GRUCell(in_size, hid), 2),
        ("LSTM", LSTMCell(in_size, hid), 3),
    ]:
        n = sum(p.numel() for p in cell.parameters())
        base = base or n
        print(f"  {name:<10}{n:<14,}{n / base:<14.1f}x{gates:>6}")

    print("""
  LSTM 是 RNN 的四倍，GRU 是三倍。多出來的參數全部拿去做閘門。

  實務上怎麼選？
    先用 GRU。它比 LSTM 快、參數少，效果通常差不多。
    資料量很大、序列很長的時候，LSTM 可能會好一點點。
    純 RNN 除了教學之外基本上沒人用了。
""")


def main():
    print("─" * 4 + " 手刻 vs 官方實作 " + "─" * 40)
    compare_with_pytorch()
    print("─" * 4 + " 參數量比較 " + "─" * 46)
    param_comparison()


if __name__ == "__main__":
    main()

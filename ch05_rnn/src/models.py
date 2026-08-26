"""
5.3.4　一個完整的情感分類模型

支援 RNN / LSTM / GRU 三選一，支援雙向與多層堆疊。
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

RNN_TYPES = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}


class RNNClassifier(nn.Module):
    """
    Embedding -> RNN/LSTM/GRU -> 取最後一個真實時間步 -> Dropout -> Linear

    參數
    ----
    rnn_type      'rnn' / 'lstm' / 'gru'
    bidirectional 5.3.1 雙向，讓模型也能從後面讀回來
    num_layers    5.3.2 多層堆疊
    """

    def __init__(self, vocab_size, embed_dim=64, hidden_size=64, num_classes=2,
                 rnn_type="lstm", num_layers=1, bidirectional=False,
                 dropout=0.3, pad_idx=0):
        super().__init__()
        rnn_type = rnn_type.lower()
        if rnn_type not in RNN_TYPES:
            raise ValueError(f"rnn_type 要是 {list(RNN_TYPES)} 其中之一")

        self.rnn_type = rnn_type
        self.bidirectional = bidirectional
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        self.rnn = RNN_TYPES[rnn_type](
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            # 注意：dropout 只作用在「層與層之間」，單層時 PyTorch 會警告，所以設 0
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * (2 if bidirectional else 1), num_classes)

    def forward(self, x, lengths=None):
        """
        x:       (batch, seq_len)
        lengths: (batch,)  每句的真實長度。給了才會做 pack。
        """
        emb = self.embedding(x)                       # (B, L, E)

        if lengths is not None:
            packed = pack_padded_sequence(
                emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, state = self.rnn(packed)
            out, _ = pad_packed_sequence(out, batch_first=True)
        else:
            out, state = self.rnn(emb)

        # LSTM 回傳的是 (h, c)，其他只回傳 h
        h = state[0] if self.rnn_type == "lstm" else state
        # h 形狀 (num_layers * num_directions, batch, hidden)

        if self.bidirectional:
            # 取最後一層的正向和反向，接起來
            h = torch.cat([h[-2], h[-1]], dim=-1)     # (B, hidden*2)
        else:
            h = h[-1]                                  # (B, hidden)

        return self.fc(self.dropout(h))

    @torch.no_grad()
    def predict(self, x, lengths=None):
        self.eval()
        logits = self(x, lengths)
        probs = logits.softmax(-1)
        return probs.argmax(-1), probs


def why_bidirectional():
    print("""
  5.3.1　雙向，讓模型也能從後面讀回來

  單向 RNN 讀到「這家店的東西不」的時候，還不知道後面是
      「不錯」  -> 正面
      「不好吃」-> 負面

  雙向的做法：跑兩條 RNN，一條從左讀到右，一條從右讀到左，最後接起來。
  每個位置都同時看得到前文和後文。

  代價
    參數和計算量都變兩倍
    ★ 不能用在生成任務。因為生成的時候「後面」還不存在。
      這件事在第 8 章講 BERT 和 GPT 的差別時會是關鍵。
      BERT 是雙向的（所以只能理解不能生成），GPT 是單向的（所以能生成）。
""")


def why_multilayer():
    print("""
  5.3.2　多層堆疊與 dropout

  把第一層的輸出當成第二層的輸入。直覺上：
      第一層學到局部的詞組模式
      第二層學到更抽象的句子結構

  實務上 2 到 3 層就夠了，再多通常不會更好，而且更難訓練。
  這跟第 7 章 Transformer 動輒堆 12、24、96 層很不一樣，
  原因就是 RNN 沒有殘差連接可以幫梯度鋪路。

  ★ 一個容易踩的坑
    nn.LSTM(..., dropout=0.3) 的 dropout 只作用在「層與層之間」。
    num_layers=1 的時候它什麼都不做，而且 PyTorch 會給你一個警告。
    要對輸出做 dropout，得自己在外面加一個 nn.Dropout。
""")


if __name__ == "__main__":
    why_bidirectional()
    why_multilayer()

    print("─" * 4 + " 各種設定的參數量 " + "─" * 40)
    print(f"  {'設定':<34}{'參數量'}")
    print("  " + "─" * 50)
    for kwargs, label in [
        (dict(rnn_type="rnn"), "RNN 單層單向"),
        (dict(rnn_type="gru"), "GRU 單層單向"),
        (dict(rnn_type="lstm"), "LSTM 單層單向"),
        (dict(rnn_type="lstm", bidirectional=True), "LSTM 單層雙向"),
        (dict(rnn_type="lstm", num_layers=2, bidirectional=True), "LSTM 雙層雙向"),
    ]:
        m = RNNClassifier(vocab_size=1000, **kwargs)
        print(f"  {label:<34}{sum(p.numel() for p in m.parameters()):>12,}")

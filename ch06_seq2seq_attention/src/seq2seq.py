"""
6.1　從分類到生成，Seq2Seq 架構

Encoder 讀完整句，壓成一個 context vector；Decoder 拿著它一個字一個字生成。
"""
import random

import torch
import torch.nn as nn


class Encoder(nn.Module):
    """讀完整句，把它壓成一個向量。

    這個「壓成一個向量」就是 6.3.1 資訊瓶頸的來源。
    """

    def __init__(self, vocab_size, embed_dim=64, hidden_size=128,
                 num_layers=1, dropout=0.1, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.rnn = nn.GRU(embed_dim, hidden_size, num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0.0)

    def forward(self, src):
        """
        src: (B, S)
        回傳
          outputs (B, S, H)  每個位置的表示 —— Attention 要用
          hidden  (L, B, H)  最後一步 —— 沒有 Attention 時就只靠它
        """
        emb = self.embedding(src)
        outputs, hidden = self.rnn(emb)
        return outputs, hidden


class Decoder(nn.Module):
    """一個字一個字往外吐。"""

    def __init__(self, vocab_size, embed_dim=64, hidden_size=128,
                 num_layers=1, dropout=0.1, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.rnn = nn.GRU(embed_dim, hidden_size, num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward_step(self, token, hidden):
        """走一步。

        token:  (B, 1)
        hidden: (L, B, H)
        回傳 logits (B, vocab), 新的 hidden
        """
        emb = self.embedding(token)               # (B, 1, E)
        out, hidden = self.rnn(emb, hidden)       # (B, 1, H)
        return self.fc(out.squeeze(1)), hidden


class Seq2Seq(nn.Module):
    """把 Encoder 和 Decoder 接起來。"""

    def __init__(self, encoder, decoder, sos_idx=1, eos_idx=2, pad_idx=0):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.sos_idx, self.eos_idx, self.pad_idx = sos_idx, eos_idx, pad_idx

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        """訓練用。

        ★ teacher forcing 是什麼？
          生成第 3 個字的時候，要餵給模型的「上一個字」有兩種選擇：
            (a) 正確答案裡的第 2 個字         <- teacher forcing
            (b) 模型自己剛剛預測出來的第 2 個字 <- free running

          全部用 (a)：訓練收斂快，但推論時模型沒看過自己的錯誤，
                      一錯就會連環錯（exposure bias）
          全部用 (b)：訓練初期模型亂講，等於在學垃圾
          折衷：擲骰子，一半一半。這就是 teacher_forcing_ratio
        """
        batch, tgt_len = tgt.shape
        vocab = self.decoder.fc.out_features

        _, hidden = self.encoder(src)
        token = tgt[:, 0].unsqueeze(1)            # <sos>
        outputs = torch.zeros(batch, tgt_len - 1, vocab, device=src.device)

        for t in range(tgt_len - 1):
            logits, hidden = self.decoder.forward_step(token, hidden)
            outputs[:, t] = logits

            use_teacher = random.random() < teacher_forcing_ratio
            token = (tgt[:, t + 1] if use_teacher else logits.argmax(-1)).unsqueeze(1)

        return outputs

    @torch.no_grad()
    def generate(self, src, max_len=12):
        """推論用：一路生成到 <eos> 或長度上限。"""
        self.eval()
        batch = src.size(0)
        _, hidden = self.encoder(src)

        token = torch.full((batch, 1), self.sos_idx, device=src.device, dtype=torch.long)
        result, done = [], torch.zeros(batch, dtype=torch.bool, device=src.device)

        for _ in range(max_len):
            logits, hidden = self.decoder.forward_step(token, hidden)
            token = logits.argmax(-1, keepdim=True)
            result.append(token)
            done |= (token.squeeze(1) == self.eos_idx)
            if done.all():
                break

        return torch.cat(result, dim=1)


def explain_flow():
    print("""
  6.1.2　Seq2Seq 的完整流程

    輸入「3 1 4」
        │
        ▼  Encoder（GRU）從左讀到右
    h1 -> h2 -> h3
                └──> context vector  ← 整句話被壓成這一個向量
                        │
                        ▼  當成 Decoder 的初始 hidden
    <sos> -> "three" -> "one" -> "four" -> <eos>

  6.1.1　從分類到生成，差在哪？

    分類：輸出是固定的幾個選項，一次算完
    生成：輸出長度不固定，而且每一步都依賴上一步的結果

    所以生成一定有一個迴圈，而且無法平行。
    這件事在第 8 章講 KV Cache、第 7 章講 Transformer 為什麼快，
    都會再提到。
""")


if __name__ == "__main__":
    explain_flow()

    enc = Encoder(14, 64, 128)
    dec = Decoder(14, 64, 128)
    model = Seq2Seq(enc, dec)

    src = torch.randint(4, 14, (2, 6))
    tgt = torch.randint(4, 14, (2, 8))
    tgt[:, 0] = 1                      # <sos>

    out = model(src, tgt)
    print(f"  src  {tuple(src.shape)}")
    print(f"  tgt  {tuple(tgt.shape)}")
    print(f"  輸出 {tuple(out.shape)}   <- (batch, tgt_len-1, vocab)")
    print(f"  生成 {tuple(model.generate(src).shape)}")

"""
6.4.4　用 PyTorch 實作帶 Attention 的 Seq2Seq

跟 seq2seq.py 的差別只有一個：Decoder 每一步都回頭看 Encoder 的所有輸出。
"""
import random

import torch
import torch.nn as nn

from .attention import BahdanauAttention, ScaledDotProductAttention
from .seq2seq import Encoder

ATTENTIONS = {"dot": ScaledDotProductAttention, "bahdanau": BahdanauAttention}


class AttnDecoder(nn.Module):
    """帶 Attention 的 Decoder。

    每一步做四件事：
      1. 用目前的 hidden 當 Q，去查 Encoder 的所有輸出
      2. 得到 context（這一步該重點看哪些位置的加權結果）
      3. 把 context 跟這一步的輸入接起來，餵給 GRU
      4. 輸出 logits
    """

    def __init__(self, vocab_size, embed_dim=64, hidden_size=128,
                 attn_type="dot", dropout=0.1, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        attn_cls = ATTENTIONS[attn_type]
        self.attention = attn_cls(hidden_size) if attn_type == "bahdanau" else attn_cls()

        # 輸入是 [embedding; context]，所以維度要相加
        self.rnn = nn.GRU(embed_dim + hidden_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        # 輸出時把 hidden 和 context 一起考慮，效果更好
        self.fc = nn.Linear(hidden_size * 2, vocab_size)

    def forward_step(self, token, hidden, enc_outputs, src_mask=None):
        """
        token:       (B, 1)
        hidden:      (1, B, H)
        enc_outputs: (B, S, H)
        回傳 logits (B, V), hidden, attn_weights (B, S)
        """
        query = hidden[-1]                                   # (B, H)
        context, weights = self.attention(query, enc_outputs, enc_outputs, src_mask)

        emb = self.embedding(token)                          # (B, 1, E)
        rnn_in = torch.cat([emb, context.unsqueeze(1)], dim=-1)
        out, hidden = self.rnn(rnn_in, hidden)               # (B, 1, H)

        combined = torch.cat([out.squeeze(1), context], dim=-1)
        return self.fc(self.dropout(combined)), hidden, weights


class Seq2SeqAttn(nn.Module):
    def __init__(self, encoder, decoder, sos_idx=1, eos_idx=2, pad_idx=0):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.sos_idx, self.eos_idx, self.pad_idx = sos_idx, eos_idx, pad_idx

    def _mask(self, src):
        return (src != self.pad_idx).long()

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        batch, tgt_len = tgt.shape
        vocab = self.decoder.fc.out_features
        mask = self._mask(src)

        enc_outputs, hidden = self.encoder(src)
        token = tgt[:, 0].unsqueeze(1)
        outputs = torch.zeros(batch, tgt_len - 1, vocab, device=src.device)

        for t in range(tgt_len - 1):
            logits, hidden, _ = self.decoder.forward_step(token, hidden, enc_outputs, mask)
            outputs[:, t] = logits
            use_teacher = random.random() < teacher_forcing_ratio
            token = (tgt[:, t + 1] if use_teacher else logits.argmax(-1)).unsqueeze(1)

        return outputs

    @torch.no_grad()
    def generate(self, src, max_len=12, return_attention=False):
        """推論，可以順便把注意力權重帶回來畫熱力圖。"""
        self.eval()
        batch = src.size(0)
        mask = self._mask(src)
        enc_outputs, hidden = self.encoder(src)

        token = torch.full((batch, 1), self.sos_idx, device=src.device, dtype=torch.long)
        tokens, attns = [], []
        done = torch.zeros(batch, dtype=torch.bool, device=src.device)

        for _ in range(max_len):
            logits, hidden, w = self.decoder.forward_step(token, hidden, enc_outputs, mask)
            token = logits.argmax(-1, keepdim=True)
            tokens.append(token)
            attns.append(w)
            done |= (token.squeeze(1) == self.eos_idx)
            if done.all():
                break

        out = torch.cat(tokens, dim=1)
        if return_attention:
            return out, torch.stack(attns, dim=1)     # (B, tgt_len, src_len)
        return out


def build(src_vocab, tgt_vocab, embed_dim=64, hidden_size=128,
          attn_type="dot", dropout=0.1, use_attention=True):
    """工廠函式：一行建出有 / 沒有 Attention 的模型，方便做對照實驗。"""
    from .seq2seq import Decoder, Seq2Seq

    enc = Encoder(src_vocab, embed_dim, hidden_size, dropout=dropout)
    if use_attention:
        dec = AttnDecoder(tgt_vocab, embed_dim, hidden_size, attn_type, dropout)
        return Seq2SeqAttn(enc, dec)
    dec = Decoder(tgt_vocab, embed_dim, hidden_size, dropout=dropout)
    return Seq2Seq(enc, dec)


if __name__ == "__main__":
    m = build(14, 14)
    src = torch.randint(4, 14, (2, 8))
    tgt = torch.randint(4, 14, (2, 10))
    tgt[:, 0] = 1

    out = m(src, tgt)
    gen, attn = m.generate(src, return_attention=True)
    print(f"訓練輸出   {tuple(out.shape)}")
    print(f"生成結果   {tuple(gen.shape)}")
    print(f"注意力權重 {tuple(attn.shape)}   <- (batch, 生成長度, 原句長度)")
    print(f"參數量     {sum(p.numel() for p in m.parameters()):,}")

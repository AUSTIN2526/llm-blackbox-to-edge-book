"""
7.6.4　從零組一個完整的 Transformer

Encoder + Decoder 全套，可以真的訓練起來做翻譯。
"""
import torch
import torch.nn as nn

from .blocks import DecoderBlock, EncoderBlock
from .masks import causal_mask, padding_mask
from .positional import LearnedPositionalEncoding, SinusoidalPositionalEncoding


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=256, num_heads=8, num_layers=4,
                 d_ff=None, max_len=512, dropout=0.1, pad_idx=0,
                 pos_type="sinusoidal", pre_ln=True):
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos = (SinusoidalPositionalEncoding(d_model, max_len, dropout)
                    if pos_type == "sinusoidal"
                    else LearnedPositionalEncoding(d_model, max_len, dropout))

        self.layers = nn.ModuleList([
            EncoderBlock(d_model, num_heads, d_ff, dropout, pre_ln)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model) if pre_ln else nn.Identity()

    def forward(self, src, src_mask=None):
        # ★ 7.6.4 的細節：Embedding 要乘上 sqrt(d_model)
        #   因為位置編碼的數值範圍大約在 -1 到 1，而 Embedding 初始化的值很小，
        #   不放大的話詞的資訊會被位置資訊蓋過去。
        x = self.pos(self.embedding(src) * (self.d_model ** 0.5))
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)


class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model=256, num_heads=8, num_layers=4,
                 d_ff=None, max_len=512, dropout=0.1, pad_idx=0,
                 pos_type="sinusoidal", pre_ln=True, tie_weights=False):
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos = (SinusoidalPositionalEncoding(d_model, max_len, dropout)
                    if pos_type == "sinusoidal"
                    else LearnedPositionalEncoding(d_model, max_len, dropout))

        self.layers = nn.ModuleList([
            DecoderBlock(d_model, num_heads, d_ff, dropout, pre_ln)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model) if pre_ln else nn.Identity()
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        if tie_weights:
            # 權重綁定（Weight Tying）：輸出層跟 Embedding 共用同一組權重。
            # 可以省下 vocab_size × d_model 個參數，而且效果通常更好。
            # 第 8 章你會看到 GPT-2 就是這樣做的。
            self.lm_head.weight = self.embedding.weight

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
        x = self.pos(self.embedding(tgt) * (self.d_model ** 0.5))
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, memory_mask)
        return self.lm_head(self.norm(x))


class Transformer(nn.Module):
    """完整的 Encoder-Decoder Transformer。"""

    def __init__(self, src_vocab, tgt_vocab, d_model=256, num_heads=8,
                 num_layers=4, d_ff=None, max_len=512, dropout=0.1,
                 pad_idx=0, sos_idx=1, eos_idx=2,
                 pos_type="sinusoidal", pre_ln=True, tie_weights=False):
        super().__init__()
        self.pad_idx, self.sos_idx, self.eos_idx = pad_idx, sos_idx, eos_idx

        self.encoder = TransformerEncoder(
            src_vocab, d_model, num_heads, num_layers, d_ff, max_len,
            dropout, pad_idx, pos_type, pre_ln)
        self.decoder = TransformerDecoder(
            tgt_vocab, d_model, num_heads, num_layers, d_ff, max_len,
            dropout, pad_idx, pos_type, pre_ln, tie_weights)

        self._init_weights()

    def _init_weights(self):
        """Xavier 初始化。Transformer 對初始化很敏感，不初始化容易訓不動。"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_masks(self, src, tgt):
        """三種 mask 一次做好。7.6.3 那張表的程式版本。"""
        src_mask = padding_mask(src, self.pad_idx)                        # (B, 1, S)
        tgt_pad = padding_mask(tgt, self.pad_idx)                         # (B, 1, T)
        tgt_causal = causal_mask(tgt.size(1), tgt.device)                 # (T, T)
        tgt_mask = tgt_pad & tgt_causal                                   # (B, T, T)
        # ★ Cross-Attention 遮的是「原文的 padding」，不是目標的
        memory_mask = src_mask
        return src_mask, tgt_mask, memory_mask

    def forward(self, src, tgt):
        src_mask, tgt_mask, memory_mask = self.make_masks(src, tgt)
        memory = self.encoder(src, src_mask)
        return self.decoder(tgt, memory, tgt_mask, memory_mask)

    @torch.no_grad()
    def generate(self, src, max_len=20, greedy=True, temperature=1.0):
        """自迴歸生成。

        ★ 注意這裡每一步都把整個已生成序列重新算一次，這很浪費。
          第 7.7.3 和第 8 章的 KV Cache 就是為了解決這件事。
        """
        self.eval()
        device = src.device
        src_mask = padding_mask(src, self.pad_idx)
        memory = self.encoder(src, src_mask)

        tgt = torch.full((src.size(0), 1), self.sos_idx, device=device, dtype=torch.long)
        finished = torch.zeros(src.size(0), dtype=torch.bool, device=device)

        for _ in range(max_len):
            tgt_mask = (padding_mask(tgt, self.pad_idx) &
                        causal_mask(tgt.size(1), device))
            logits = self.decoder(tgt, memory, tgt_mask, src_mask)[:, -1]

            if greedy:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                nxt = torch.multinomial((logits / temperature).softmax(-1), 1)

            tgt = torch.cat([tgt, nxt], dim=1)
            finished |= (nxt.squeeze(1) == self.eos_idx)
            if finished.all():
                break

        return tgt[:, 1:]      # 去掉 <sos>

    @torch.no_grad()
    def get_attention_maps(self, src, layer=-1):
        """取出某一層的注意力權重，用來畫熱力圖。"""
        self.eval()
        src_mask = padding_mask(src, self.pad_idx)
        x = self.encoder.pos(self.encoder.embedding(src) * (self.encoder.d_model ** 0.5))

        layers = self.encoder.layers
        idx = layer if layer >= 0 else len(layers) + layer
        for i, blk in enumerate(layers):
            if i == idx:
                h = blk.norm1(x) if blk.pre_ln else x
                _, w = blk.attn(h, mask=src_mask, return_weights=True)
                return w        # (B, heads, n, n)
            x = blk(x, src_mask)
        return None


class TransformerEncoderClassifier(nn.Module):
    """只用 Encoder 的分類模型。這就是 BERT 的形狀（第 8 章）。"""

    def __init__(self, vocab_size, num_classes=2, d_model=128, num_heads=4,
                 num_layers=2, dropout=0.1, pad_idx=0, max_len=512):
        super().__init__()
        self.pad_idx = pad_idx
        self.encoder = TransformerEncoder(
            vocab_size, d_model, num_heads, num_layers,
            max_len=max_len, dropout=dropout, pad_idx=pad_idx)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, ids):
        mask = padding_mask(ids, self.pad_idx)
        h = self.encoder(ids, mask)                        # (B, n, d)
        # mean pooling，記得排除 padding（第 5 章、第 9 章都講過同一件事）
        m = (ids != self.pad_idx).unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.classifier(pooled)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Transformer(src_vocab=100, tgt_vocab=100, d_model=128,
                        num_heads=4, num_layers=2)

    src = torch.randint(3, 100, (2, 10))
    tgt = torch.randint(3, 100, (2, 12))
    src[:, -2:] = 0        # 加點 padding
    tgt[:, 0] = 1          # <sos>

    out = model(src, tgt)
    print(f"src        {tuple(src.shape)}")
    print(f"tgt        {tuple(tgt.shape)}")
    print(f"輸出 logits {tuple(out.shape)}")
    print(f"生成       {tuple(model.generate(src, max_len=8).shape)}")
    print(f"注意力圖   {tuple(model.get_attention_maps(src).shape)}")
    print(f"參數量     {sum(p.numel() for p in model.parameters()):,}")

    print("""
恭喜，你剛剛從零蓋出了一個 Transformer。

它的組成
  Embedding × sqrt(d_model)
  + 位置編碼
  + N 層 Encoder Block   (Self-Attn + FFN，各配殘差和 LayerNorm)
  + N 層 Decoder Block   (Masked Self-Attn + Cross-Attn + FFN)
  + LM Head

第 8 章我們會打開 Hugging Face 的原始碼，
你會發現 BertModel 和 GPT2Model 跟你剛剛寫的幾乎一模一樣，
只是變數名字不同、多了很多工程細節。
""")

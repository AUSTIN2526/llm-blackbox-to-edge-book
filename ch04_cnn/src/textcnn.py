"""
4.5　TextCNN 實戰

架構
    Embedding -> 多種 kernel_size 的 Conv1d -> ReLU -> GlobalMaxPool
              -> concat -> Dropout -> Linear -> logits

核心想法：同時開好幾種 kernel_size，一次抓不同長度的詞組。
    k=2 抓 bigram（不錯、很棒）
    k=3 抓 trigram（不好吃、有夠讚）
    k=4 抓四字詞（物超所值）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, num_classes=2,
                 kernel_sizes=(2, 3, 4), num_filters=32,
                 dropout=0.3, pad_idx=0):
        super().__init__()          # 第 2 章 2.3.4：沒寫這行參數登記不到

        # padding_idx=0 告訴 Embedding：第 0 號是 <pad>，它的向量永遠是 0，
        # 而且不參與梯度更新。這是「告訴模型哪些東西是假的」的第一次出現。
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        # 用 ModuleList 裝多個卷積層。
        # 注意不能用普通的 Python list，那樣 PyTorch 不會把它們登記成子模組，
        # model.parameters() 就抓不到，optimizer 什麼都訓練不到。
        # 第 8 章拆 HF 原始碼時，你會在 BertEncoder 裡看到同一個寫法。
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim,
                      out_channels=num_filters,
                      kernel_size=k)
            for k in kernel_sizes
        ])

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x, mask=None):
        """
        x: (batch, seq_len)   input_ids
        回傳: (batch, num_classes)   logits，注意沒有 softmax
        """
        # (batch, seq) -> (batch, seq, embed)
        emb = self.embedding(x)

        # 4.5.2 最常見的錯誤就在這裡：
        # Conv1d 要的形狀是 (batch, channels, length)，
        # 但 Embedding 吐出來的是 (batch, length, channels)。
        # 一定要 transpose，不然形狀對不上。
        emb = emb.transpose(1, 2)              # (batch, embed, seq)

        feats = []
        for conv in self.convs:
            h = F.relu(conv(emb))              # (batch, filters, seq-k+1)
            # Global Max Pooling：整條序列只留最強的那個訊號
            # 意思是「這個 n-gram 只要出現過，不管在哪裡都算數」
            h = F.max_pool1d(h, h.size(2)).squeeze(2)   # (batch, filters)
            feats.append(h)

        h = torch.cat(feats, dim=1)            # (batch, filters * n_kernels)
        h = self.dropout(h)                    # 只在 model.train() 時生效
        return self.fc(h)                      # (batch, num_classes) —— logits

    @torch.no_grad()
    def predict(self, x):
        """推論用。包了 no_grad 省記憶體，也記得切 eval 模式。"""
        self.eval()
        logits = self(x)
        probs = logits.softmax(dim=-1)
        return probs.argmax(dim=-1), probs


def debug_shapes(vocab_size=100, seq_len=20, batch=4):
    """4.5.2　常見錯誤與除錯：把每一步的形狀印出來。

    形狀對不上是這一章最常見的問題。除錯的第一招永遠是印 shape。
    """
    model = TextCNN(vocab_size)
    x = torch.randint(0, vocab_size, (batch, seq_len))

    print(f"  {'步驟':<34}{'形狀'}")
    print("  " + "─" * 58)
    print(f"  {'input_ids':<34}{tuple(x.shape)}")

    emb = model.embedding(x)
    print(f"  {'after Embedding':<34}{tuple(emb.shape)}")

    emb_t = emb.transpose(1, 2)
    print(f"  {'after transpose(1,2)  <- 關鍵':<34}{tuple(emb_t.shape)}")

    for conv in model.convs:
        h = F.relu(conv(emb_t))
        print(f"  {f'after Conv1d(k={conv.kernel_size[0]})':<34}{tuple(h.shape)}")
        p = F.max_pool1d(h, h.size(2)).squeeze(2)
        print(f"  {'  after GlobalMaxPool':<34}{tuple(p.shape)}")

    out = model(x)
    print(f"  {'final logits':<34}{tuple(out.shape)}")

    print("""
  三個最常見的錯誤
  ────────────────
  1. 忘記 transpose
     RuntimeError: Given groups=1, weight of size [...], expected input[...]
     -> Conv1d 要 (batch, channels, length)，Embedding 給你 (batch, length, channels)

  2. 序列比 kernel_size 短
     句子只有 2 個字，但你開了 kernel_size=4，輸出長度變成負的直接爆掉
     -> 解法：padding，或在資料層面過濾掉太短的句子

  3. 在模型最後加了 Softmax
     nn.CrossEntropyLoss 內部已經做了。做兩次梯度會變超小，訓練慢到你以為壞了
""")


if __name__ == "__main__":
    debug_shapes()

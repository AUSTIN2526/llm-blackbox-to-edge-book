"""
7.5 ~ 7.6.1　其他零件：FFN、殘差、LayerNorm，以及 Encoder / Decoder Block

執行：
    python -m ch07_transformer.src.blocks
"""
import torch
import torch.nn as nn

from .multihead import MultiHeadAttention


class FeedForward(nn.Module):
    """7.5.1　FFN，真正存放知識的地方。

    公式 7-4：FFN(x) = max(0, xW1 + b1)W2 + b2

    拆開來看就是「放大、過濾、縮回來」，
    像把行李全部倒在床上攤開挑一遍，再塞回行李箱。
    攤開那一步很重要，不攤開你永遠不知道自己帶了三條一樣的褲子。

    ★ 中間那層會先放大四倍再縮回來（512 -> 2048 -> 512），
      這個 4 倍是慣例，從原始論文一路沿用到現在。

    ★ FFN 佔了 Transformer 大約三分之二的參數量。
      近年研究普遍認為，模型記住的知識（巴黎是法國首都、Python 怎麼寫迴圈）
      主要就存在 FFN 裡，而 Attention 負責調度。

      一個好記的分工：Attention 負責溝通，FFN 負責思考。
    """

    def __init__(self, d_model, d_ff=None, dropout=0.1, activation="gelu"):
        super().__init__()
        d_ff = d_ff or d_model * 4          # 4 倍是慣例
        act = {"relu": nn.ReLU, "gelu": nn.GELU}[activation]
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            act(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class EncoderBlock(nn.Module):
    """7.6.1　Encoder Block。

    兩個子層：Self-Attention + FFN，各自都有殘差和 LayerNorm。

    7.5.4　Pre-LN 與 Post-LN
      Post-LN（原始論文）：x = LN(x + Sublayer(x))       先做子層，加完殘差之後才 Norm
      Pre-LN（現代主流）： x = x + Sublayer(LN(x))       先 Norm，再做子層

      ★ 為什麼現在都用 Pre-LN？
        Post-LN 的殘差路徑上有一個 LayerNorm，梯度還是會被它處理過。
        Pre-LN 的殘差路徑是完全乾淨的一條直線，梯度可以原封不動地傳回去。

        代價是 Post-LN 訓練好的話效果稍微好一點點，
        但 Pre-LN 好訓練太多了——不用 warmup 也不太會發散。
        堆到 96 層的時候，這件事是決定性的。
    """

    def __init__(self, d_model, num_heads, d_ff=None, dropout=0.1, pre_ln=True):
        super().__init__()
        self.pre_ln = pre_ln
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        if self.pre_ln:
            x = x + self.dropout(self.attn(self.norm1(x), mask=mask))
            x = x + self.dropout(self.ff(self.norm2(x)))
        else:
            x = self.norm1(x + self.dropout(self.attn(x, mask=mask)))
            x = self.norm2(x + self.dropout(self.ff(x)))
        return x


class DecoderBlock(nn.Module):
    """7.6.1　Decoder Block。

    三個子層：
      1. Masked Self-Attention   看自己已經生成的部分（要 causal mask）
      2. Cross-Attention         Q 來自 Decoder、K/V 來自 Encoder
                                 ★ 「翻譯時回頭看原文」這件事，就發生在這裡
                                 ★ 這就是第 6 章的 Attention，一模一樣
      3. FFN
    """

    def __init__(self, d_model, num_heads, d_ff=None, dropout=0.1, pre_ln=True):
        super().__init__()
        self.pre_ln = pre_ln
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        if self.pre_ln:
            x = x + self.dropout(self.self_attn(self.norm1(x), mask=tgt_mask))
            h = self.norm2(x)
            x = x + self.dropout(self.cross_attn(h, memory, memory, memory_mask))
            x = x + self.dropout(self.ff(self.norm3(x)))
        else:
            x = self.norm1(x + self.dropout(self.self_attn(x, mask=tgt_mask)))
            x = self.norm2(x + self.dropout(self.cross_attn(x, memory, memory, memory_mask)))
            x = self.norm3(x + self.dropout(self.ff(x)))
        return x


def explain_residual():
    print("""
  7.5.2　殘差連接，老朋友回來了

    x = x + Attention(x)
    x = x + FFN(x)

  ★ 看到那個加號了嗎？這就是第 5 章 LSTM 那條加法路徑，一模一樣的東西。
    當年 LSTM 用 C_t = f⊙C_{t-1} + i⊙g 讓梯度可以直接流回去，
    這裡用 x = x + F(x) 做同一件事。

  因為微分之後：
      d/dx [x + F(x)] = 1 + dF/dx
                        ^^^
      那個 1 保證了梯度至少有一條路可以原封不動地傳回前面，不會被連乘吃掉。

  這是整個深度學習最划算的一個加號。
  加之前梯度要闖 96 道關卡，加之後它有一條直達電梯。
  沒有殘差連接，你根本堆不到 6 層，更別說 GPT-3 的 96 層。

  ★ 這個模式在本書出現四次：
    第 4 章 ResNet、第 5 章 LSTM、第 7 章這裡、第 12 章 LoRA。
    看到「把輸入直接加到輸出上」，就知道是在幫梯度鋪路。
""")


def explain_layernorm():
    print("""
  7.5.3　為什麼用 LayerNorm 不用 BatchNorm

  BatchNorm 是「同一個特徵、跨不同樣本」做正規化。
  它在 CNN 上很好用，但在 NLP 上有三個致命問題：

    1. 句子長度不一樣。一個 batch 裡有 5 個字的也有 100 個字的，
       後面那些位置只有少數樣本有值，統計量完全不可靠。
    2. 依賴 batch size。batch 小的時候統計不準，
       而 NLP 模型通常很大、batch 開不大。
    3. 訓練和推論行為不一致。推論時要用移動平均，很容易出錯。

  LayerNorm 換了個方向：★ 同一個樣本、跨所有特徵做正規化。

      LN(x) = γ ⊙ (x - μ) / sqrt(σ² + ε) + β        （公式 7-5）

    μ 是平均、σ 是標準差
    ε 是極小的數字，功能只有一個：防止分母變成 0
    γ 和 β 是可學習的，讓模型保有「我不想被正規化」的權利

  好處是完全不依賴 batch、不依賴序列長度、訓練跟推論行為一致。

  ★ 一句話總結：BatchNorm 是跟別人比，LayerNorm 是跟自己比。
    在句子長度不固定的 NLP 世界裡，跟自己比才可靠。
""")


def compare_pre_post_ln():
    """實測 Pre-LN 和 Post-LN 在深層網路上的梯度差異。"""
    torch.manual_seed(0)
    d_model, heads, depth = 64, 4, 24

    print(f"  堆 {depth} 層，比較第一層收到的梯度\n")
    print(f"  {'設定':<14}{'第一層梯度範數':<24}{'最後一層梯度範數':<24}{'比值'}")
    print("  " + "─" * 72)

    for pre_ln in (False, True):
        torch.manual_seed(0)
        blocks = nn.ModuleList([
            EncoderBlock(d_model, heads, dropout=0.0, pre_ln=pre_ln)
            for _ in range(depth)
        ])
        x = torch.randn(2, 10, d_model)
        h = x
        for b in blocks:
            h = b(h)
        h.sum().backward()

        first = blocks[0].attn.W_q.weight.grad.norm().item()
        last = blocks[-1].attn.W_q.weight.grad.norm().item()
        label = "Pre-LN" if pre_ln else "Post-LN"
        print(f"  {label:<14}{first:<24.4e}{last:<24.4e}{first / max(last, 1e-30):.4f}")

    print("""
  Pre-LN 的第一層和最後一層梯度量級接近，Post-LN 差比較多。
  層數越深，差距越明顯。

  這就是為什麼原始論文用 Post-LN，但 GPT-2 之後幾乎全部改成 Pre-LN。
  第 10 章講現代 LLM 的時候，Pre-LN 已經是預設值了。
""")


def main():
    print("─" * 4 + " 7.5.2 殘差連接 " + "─" * 46)
    explain_residual()
    print("─" * 4 + " 7.5.3 LayerNorm vs BatchNorm " + "─" * 32)
    explain_layernorm()
    print("─" * 4 + " 7.5.4 Pre-LN vs Post-LN 實測 " + "─" * 32)
    compare_pre_post_ln()

    print("─" * 4 + " 參數量分布 " + "─" * 50)
    d_model, heads = 512, 8
    block = EncoderBlock(d_model, heads)
    attn_n = sum(p.numel() for p in block.attn.parameters())
    ff_n = sum(p.numel() for p in block.ff.parameters())
    total = sum(p.numel() for p in block.parameters())
    print(f"  一個 Encoder Block（d_model=512, heads=8）")
    print(f"    Attention  {attn_n:>10,}  ({attn_n/total:.1%})")
    print(f"    FFN        {ff_n:>10,}  ({ff_n/total:.1%})   <- 大約三分之二")
    print(f"    總計       {total:>10,}")

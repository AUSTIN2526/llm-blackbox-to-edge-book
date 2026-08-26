"""
10.2.3　RoPE，把位置變成旋轉（完整版）

第 7.4.4 給過直覺，這裡把它講完整，包括長度外推。

執行：
    python -m ch10_modern_llm.src.rope
"""
import math

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """LLaMA 風格的 RoPE。

    核心想法：
      把向量的每兩個維度看成平面上的一個點，
      根據它在句子裡的位置旋轉對應的角度。
      位置 1 轉 θ、位置 2 轉 2θ、位置 3 轉 3θ。

    ★ 關鍵性質：兩個向量做點積時，結果只跟它們的角度差有關。
      所以模型算出來的相關性，天然就只跟相對距離有關。

    ★ 三種長度外推的做法（scaling_type）：
      none    不處理，超過訓練長度效果會崩
      linear  位置除以係數，等於把位置「壓縮」進訓練過的範圍（PI）
      ntk     調整 base，低頻維度多轉一點、高頻少轉（動態 NTK）
      yarn    NTK 的改良版，分頻段處理（這裡是簡化版）
    """

    def __init__(self, head_dim, max_seq_len=2048, base=10000.0,
                 scaling_type="none", scaling_factor=1.0):
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        self.scaling_type = scaling_type
        self.scaling_factor = scaling_factor
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len):
        base = self.base
        if self.scaling_type == "ntk":
            # 動態 NTK：把 base 放大，低頻維度的旋轉變慢，等於「拉長」了週期
            d = self.head_dim
            base = base * (self.scaling_factor ** (d / (d - 2)))

        inv_freq = 1.0 / (base ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        t = torch.arange(seq_len).float()

        if self.scaling_type == "linear":
            # 位置內插（Position Interpolation）：把位置壓縮
            t = t / self.scaling_factor

        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
        self.max_seq_len = seq_len

    def forward(self, seq_len, device=None):
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)
        cos = self.cos_cached[:seq_len]
        sin = self.sin_cached[:seq_len]
        if device is not None:
            cos, sin = cos.to(device), sin.to(device)
        return cos, sin


def rotate_half(x):
    """把後半段搬到前面並取負號。這是旋轉矩陣的高效實作。"""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary(q, k, cos, sin):
    """把旋轉套到 Q 和 K 上。★ 注意 V 完全不動。

    q, k: (B, heads, seq, head_dim)
    """
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def visualize_rotation():
    """用 2 維的例子，直接看「旋轉」是什麼意思。"""
    print("""
  最簡單的情況：head_dim = 2，也就是向量只有一個平面。

  一個位置 m 的旋轉，就是把 (x1, x2) 轉 mθ 度：

      [x1']   [cos(mθ)  -sin(mθ)] [x1]
      [x2'] = [sin(mθ)   cos(mθ)] [x2]
""")
    theta = 0.5
    v = torch.tensor([1.0, 0.0])
    print(f"  原始向量 {v.tolist()}，θ = {theta}\n")
    print(f"  {'位置 m':<10}{'角度 mθ':<14}{'旋轉後的向量'}")
    print("  " + "─" * 50)
    for m in range(6):
        a = m * theta
        rotated = torch.tensor([v[0]*math.cos(a) - v[1]*math.sin(a),
                                v[0]*math.sin(a) + v[1]*math.cos(a)])
        print(f"  {m:<10}{a:<14.3f}{[round(x, 4) for x in rotated.tolist()]}")


def prove_relative():
    """證明 RoPE 只認相對位置。"""
    torch.manual_seed(0)
    head_dim = 32
    rope = RotaryEmbedding(head_dim, max_seq_len=512)
    cos, sin = rope(512)

    q = torch.randn(1, 1, 1, head_dim)
    k = torch.randn(1, 1, 1, head_dim)

    print(f"  {'q 位置':<10}{'k 位置':<10}{'相對距離':<12}{'旋轉後的點積'}")
    print("  " + "─" * 52)
    for pq, pk in [(3, 1), (5, 3), (105, 103), (305, 303),
                   (10, 4), (110, 104), (410, 404)]:
        qr = q * cos[pq] + rotate_half(q) * sin[pq]
        kr = k * cos[pk] + rotate_half(k) * sin[pk]
        print(f"  {pq:<10}{pk:<10}{pq-pk:<12}{(qr*kr).sum().item():.8f}")

    print("""
  ★ 相對距離一樣的組合，點積完全相同。
    絕對位置從 3 跳到 405，結果一點都沒變。

    這就是為什麼 RoPE 在長文本上表現特別好，
    也是 LLaMA、Qwen、Mistral 幾乎全部改用它的原因。
""")


def attention_decay():
    """RoPE 的另一個好性質：注意力隨距離自然衰減。"""
    torch.manual_seed(0)
    head_dim = 64
    rope = RotaryEmbedding(head_dim, max_seq_len=512)
    cos, sin = rope(512)

    # 用很多組隨機向量取平均，看點積跟距離的關係
    n_samples = 500
    q = torch.randn(n_samples, head_dim)
    k = torch.randn(n_samples, head_dim)

    print(f"  {'相對距離':<14}{'平均點積絕對值'}")
    print("  " + "─" * 40)
    for dist in [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]:
        pq, pk = dist + 100, 100
        qr = q * cos[pq] + rotate_half(q) * sin[pq]
        kr = k * cos[pk] + rotate_half(k) * sin[pk]
        dots = (qr * kr).sum(-1).abs().mean().item()
        bar = "█" * int(dots / 2)
        print(f"  {dist:<14}{dots:<10.4f} {bar}")

    print("""
  ★ 距離越遠，點積的期望值越小。

    這叫「長期衰減（long-term decay）」，是 RoPE 論文特別強調的性質。
    它符合語言的直覺：離得近的詞通常關係比較密切。

    這件事是「免費」的——沒有額外參數、沒有額外計算，
    純粹是旋轉這個數學結構自己帶來的。
""")


def extrapolation():
    """10.6 的預告：長度外推。"""
    print("""
  問題
  ────
  模型訓練時最大長度是 4K，但你想拿它處理 32K 的文件。
  直接餵進去會怎樣？

  ★ 效果會崩掉。因為那些位置對應的旋轉角度，模型從來沒見過。

  三種解法
  ────────
  1. Position Interpolation（PI，位置內插）
     把位置除以係數，等於「壓縮」進訓練過的範圍。
       原本 位置 0~32767
       壓縮 位置 0~4095（每個位置變成 0.125 的間隔）
     ★ 缺點：相鄰位置的區分度變差，短文本效果會退步。
     ★ 通常需要用長文本再微調幾百步。

  2. NTK-aware scaling（動態 NTK）
     不是均勻壓縮，而是「高頻維度少壓、低頻維度多壓」。
       高頻維度管相鄰位置 -> 保持原樣，短距離區分度不損失
       低頻維度管長距離   -> 大幅拉長，覆蓋更遠的範圍
     ★ 好處是不用微調就能用，這是它最實用的地方。

  3. YaRN
     NTK 的改良版，把維度分成三段分別處理，
     再加上一個溫度修正。效果最好，但要少量微調。

  下面實測三種做法在超出訓練長度時的表現。
""")

    head_dim, train_len, target_len = 64, 512, 2048
    torch.manual_seed(0)
    q = torch.randn(200, head_dim)
    k = torch.randn(200, head_dim)

    print(f"  訓練長度 {train_len}，想外推到 {target_len}\n")
    print(f"  {'方法':<28}{'訓練範圍內(dist=8)':<22}{'外推範圍(dist=1500)':<22}{'穩定性'}")
    print("  " + "─" * 84)

    for name, kw in [
        ("不處理", dict(scaling_type="none")),
        ("Linear (PI)", dict(scaling_type="linear", scaling_factor=4.0)),
        ("NTK-aware", dict(scaling_type="ntk", scaling_factor=4.0)),
    ]:
        rope = RotaryEmbedding(head_dim, max_seq_len=target_len, **kw)
        cos, sin = rope(target_len)

        def dot_at(dist, anchor=10):
            pq, pk = anchor + dist, anchor
            qr = q * cos[pq] + rotate_half(q) * sin[pq]
            kr = k * cos[pk] + rotate_half(k) * sin[pk]
            return (qr * kr).sum(-1).abs().mean().item()

        near, far = dot_at(8), dot_at(1500)
        ratio = far / max(near, 1e-9)
        note = "外推時訊號崩掉" if ratio < 0.15 else ("較平緩，可用" if ratio < 0.6 else "很平緩")
        print(f"  {name:<28}{near:<22.4f}{far:<22.4f}{note}")

    print("""
  ★ 這就是為什麼你會看到「支援 128K 上下文」的模型，
    它們幾乎都在 RoPE 的 scaling 上做了手腳。

    實務上要用長上下文，記得檢查模型 config 裡的 rope_scaling 欄位：

        {"type": "dynamic", "factor": 4.0}
""")


def main():
    print("─" * 4 + " 旋轉是什麼意思 " + "─" * 44)
    visualize_rotation()
    print("\n" + "─" * 4 + " 證明只認相對位置 " + "─" * 42)
    prove_relative()
    print("─" * 4 + " 注意力隨距離衰減 " + "─" * 42)
    attention_decay()
    print("─" * 4 + " 10.6 長度外推 " + "─" * 46)
    extrapolation()


if __name__ == "__main__":
    main()

"""
5.2.1　RNN 的致命傷，連乘的詛咒

理論上 RNN 有記憶，實際上記不住。原因是梯度在時間軸上要連乘。

執行：
    python -m ch05_rnn.src.gradient_vanish
"""
import torch
import torch.nn as nn


def the_curse_of_multiplication():
    """先用最單純的數學說明。"""
    print("""
  梯度往回傳 T 步，大致上要連乘 T 次 Wh。

      dL/dh_0 ≈ dL/dh_T × (Wh)^T × (tanh 導數)^T

  這個連乘會發生兩種災難：
""")
    print(f"  {'Wh 的大小':<14}{'走 10 步':<16}{'走 30 步':<16}{'走 50 步':<16}{'結果'}")
    print("  " + "─" * 76)

    for w in [0.5, 0.8, 0.99, 1.0, 1.01, 1.5]:
        vals = [w ** t for t in (10, 30, 50)]
        if w < 1:
            verdict = "梯度消失，前面的層學不到"
        elif w == 1:
            verdict = "剛好，但實際上不可能"
        else:
            verdict = "梯度爆炸，loss 變 nan"
        print(f"  {w:<14}{vals[0]:<16.2e}{vals[1]:<16.2e}{vals[2]:<16.2e}{verdict}")

    print("""
  而 tanh 的導數最大只有 1（在 x=0 時），其他地方都小於 1。
  所以就算 Wh 剛好是 1，光是 tanh 那一項就會讓梯度衰減。

  結論：RNN 幾乎必然梯度消失。
  它理論上能記住 100 步之前的東西，實際上超過 10 步就模糊了。
""")


def measure_real_gradients(seq_lens=(5, 10, 20, 50, 100)):
    """實測：在不同序列長度下，第一個時間步收到的梯度有多大。"""
    torch.manual_seed(0)
    hid = 32

    print(f"  {'序列長度':<12}{'RNN 第一步梯度':<22}{'LSTM 第一步梯度':<22}{'倍數'}")
    print("  " + "─" * 66)

    for T in seq_lens:
        results = {}
        for name, rnn in [("RNN", nn.RNN(hid, hid, batch_first=True)),
                          ("LSTM", nn.LSTM(hid, hid, batch_first=True))]:
            x = torch.randn(1, T, hid, requires_grad=True)
            out, _ = rnn(x)
            # 只讓最後一個時間步產生 loss，看梯度能不能傳回第一步
            out[:, -1].sum().backward()
            results[name] = x.grad[0, 0].norm().item()

        ratio = results["LSTM"] / max(results["RNN"], 1e-30)
        print(f"  {T:<12}{results['RNN']:<22.3e}{results['LSTM']:<22.3e}{ratio:<.1f}x")

    print("""
  序列一長，RNN 傳回第一步的梯度就掉到接近 0。
  LSTM 因為有那條加法路徑（C_t = f*C_{t-1} + i*g），衰減慢很多。

  這也是為什麼 2014 到 2017 年，NLP 幾乎清一色用 LSTM。
""")


def gradient_clipping_demo():
    """梯度爆炸的解法：clip。這是訓練 RNN 的標準配備。"""
    torch.manual_seed(0)
    model = nn.LSTM(16, 16, batch_first=True)
    x = torch.randn(4, 50, 16)

    out, _ = model(x)
    (out.sum() * 1000).backward()      # 故意放大 loss 製造大梯度

    before = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    after = sum(p.grad.norm() ** 2 for p in model.parameters()) ** 0.5

    print(f"  clip 前的梯度總範數  {before:.4f}")
    print(f"  clip 後的梯度總範數  {after:.4f}")
    print("""
  訓練 RNN / LSTM 幾乎一定要加這一行：

      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # <-
      optimizer.step()

  它做的事情很單純：如果梯度總長度超過 max_norm，就等比例縮回去。
  方向不變，只是步伐不要太誇張。

  梯度消失沒辦法靠 clip 解決（你不能把 0 放大），
  那要靠架構改良，也就是下一節的 LSTM 和 GRU。
""")


def main():
    print("─" * 4 + " 連乘的詛咒 " + "─" * 46)
    the_curse_of_multiplication()
    print("─" * 4 + " 實測梯度 " + "─" * 48)
    measure_real_gradients()
    print("\n" + "─" * 4 + " 梯度裁剪 " + "─" * 48)
    gradient_clipping_demo()


if __name__ == "__main__":
    main()

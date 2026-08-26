"""
3.4　反向傳播：手算一次就懂

這支程式把書裡的手算過程，一步一步印出來，
而且最後會跟 PyTorch 的 autograd 對答案。

你會看到手算的梯度和 loss.backward() 算出來的，小數點後六位完全一樣。

執行：
    python -m ch03_dnn.src.backprop_manual
"""
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def manual_backward():
    """一個 2-2-1 的小網路，全部手算。

    網路結構
        x (2) --W1--> h_pre (2) --sigmoid--> h (2) --W2--> y_pre (1) --> MSE

    每一步都印出來，你可以拿計算機自己驗證。
    """
    # ── 前向傳播 ──────────────────────────────────────
    x = np.array([1.0, 2.0])
    W1 = np.array([[0.1, 0.3],
                   [0.2, 0.4]])            # (in=2, out=2)
    b1 = np.array([0.0, 0.0])
    W2 = np.array([[0.5], [0.6]])          # (in=2, out=1)
    b2 = np.array([0.0])
    target = np.array([1.0])

    print("【前向傳播】")
    h_pre = x @ W1 + b1
    print(f"  1. h_pre = x @ W1 + b1        = {np.round(h_pre, 6)}")
    h = sigmoid(h_pre)
    print(f"  2. h     = sigmoid(h_pre)     = {np.round(h, 6)}")
    y = h @ W2 + b2
    print(f"  3. y     = h @ W2 + b2        = {np.round(y, 6)}")
    loss = np.mean((y - target) ** 2)
    print(f"  4. loss  = mean((y - t)^2)    = {loss:.6f}")

    # ── 反向傳播：從後面往前推 ────────────────────────
    print("\n【反向傳播】鏈鎖法則，一層一層往回乘")

    # 第 1 站：loss 對 y
    dL_dy = 2.0 * (y - target) / y.size
    print(f"  dL/dy    = 2(y-t)/N           = {np.round(dL_dy, 6)}")

    # 第 2 站：y = h @ W2 + b2
    #   對 W2：dL/dW2 = h^T · dL/dy
    #   對 h ：dL/dh  = dL/dy · W2^T
    dL_dW2 = np.outer(h, dL_dy)
    dL_db2 = dL_dy
    dL_dh = dL_dy @ W2.T
    print(f"  dL/dW2   = h^T · dL/dy        = {np.round(dL_dW2.ravel(), 6)}")
    print(f"  dL/db2   = dL/dy              = {np.round(dL_db2, 6)}")
    print(f"  dL/dh    = dL/dy · W2^T       = {np.round(dL_dh, 6)}")

    # 第 3 站：穿過 sigmoid
    #   dL/dh_pre = dL/dh * sigmoid'(h_pre) = dL/dh * h(1-h)
    dL_dh_pre = dL_dh * h * (1 - h)
    print(f"  dL/dh_pre= dL/dh * h(1-h)     = {np.round(dL_dh_pre, 6)}")
    print(f"           ^^^ 注意 h(1-h) 最大只有 0.25，這就是梯度消失的來源")

    # 第 4 站：h_pre = x @ W1 + b1
    dL_dW1 = np.outer(x, dL_dh_pre)
    dL_db1 = dL_dh_pre
    print(f"  dL/dW1   = x^T · dL/dh_pre    =\n{np.round(dL_dW1, 6)}")
    print(f"  dL/db1   = dL/dh_pre          = {np.round(dL_db1, 6)}")

    print("""
【看懂了什麼】
  1. 每一步都只做兩件事：乘上本層的局部導數、傳給前一層。這就是鏈鎖法則。
  2. 「乘上 W 的轉置」和「乘上輸入的轉置」，就是所有反向傳播的骨架。
  3. 穿過 sigmoid 那一步梯度被縮小了。層數一多，前面就收不到訊號。
""")
    return {"W1": dL_dW1, "b1": dL_db1, "W2": dL_dW2, "b2": dL_db2, "loss": loss}


def verify_with_torch(manual):
    """跟 PyTorch 對答案。"""
    try:
        import torch
    except ImportError:
        print("（沒裝 torch，跳過驗證。裝了之後再跑一次，你會看到數字完全一樣）")
        return

    x = torch.tensor([1.0, 2.0])
    W1 = torch.tensor([[0.1, 0.3], [0.2, 0.4]], requires_grad=True)
    b1 = torch.zeros(2, requires_grad=True)
    W2 = torch.tensor([[0.5], [0.6]], requires_grad=True)
    b2 = torch.zeros(1, requires_grad=True)
    target = torch.tensor([1.0])

    h = torch.sigmoid(x @ W1 + b1)
    y = h @ W2 + b2
    loss = ((y - target) ** 2).mean()
    loss.backward()          # <- 這一行做的事，就是上面我們手算的全部

    print("【跟 PyTorch 對答案】")
    print(f"  loss  手算 {manual['loss']:.6f}   torch {loss.item():.6f}")
    for name, t in [("W1", W1), ("b1", b1), ("W2", W2), ("b2", b2)]:
        diff = np.max(np.abs(manual[name].reshape(t.shape) - t.grad.numpy()))
        print(f"  {name:<4} 最大誤差 {diff:.2e}   {'完全一致' if diff < 1e-6 else '有落差'}")

    print("""
  所以 loss.backward() 就是幫你把上面那四站自動跑完。
  它不是黑盒子，它是鏈鎖法則的自動化。

  這也解釋了兩件你之後一定會遇到的事：
    1. 為什麼每次迴圈開頭要 optimizer.zero_grad()
       -> 因為 .grad 是「累加」的，不清掉會把上一批的梯度加進來
    2. 為什麼推論時要包 torch.no_grad()
       -> 因為前向傳播時它會偷偷記下整張計算圖以便回推，很吃記憶體
""")


def gradient_descent_demo():
    """3.3.2　梯度下降，往下坡的方向走。"""
    print("【梯度下降】用最簡單的 f(w) = (w-3)^2 示範")
    print("  最低點在 w=3，我們從 w=0 開始走\n")
    print(f"  {'step':<6}{'w':<12}{'f(w)':<12}{'梯度':<12}")

    w, lr = 0.0, 0.1
    for step in range(11):
        f = (w - 3) ** 2
        grad = 2 * (w - 3)
        if step % 2 == 0:
            print(f"  {step:<6}{w:<12.4f}{f:<12.4f}{grad:<12.4f}")
        w = w - lr * grad          # 這就是 optimizer.step()

    print(f"\n  最後 w = {w:.4f}，很接近 3 了")
    print("""
  三個要點
    1. 梯度指的是「上坡最快的方向」，所以要往反方向走，公式裡才有那個減號
    2. lr（學習率）決定步伐大小。太小走很久，太大會直接跨過谷底來回震盪
    3. w = w - lr * grad 這一行，就是 optimizer.step() 做的事
""")


def main():
    print("─" * 4 + " 3.3.2 梯度下降 " + "─" * 38)
    gradient_descent_demo()
    print("\n" + "─" * 4 + " 3.4 手算反向傳播 " + "─" * 36)
    manual = manual_backward()
    verify_with_torch(manual)


if __name__ == "__main__":
    main()

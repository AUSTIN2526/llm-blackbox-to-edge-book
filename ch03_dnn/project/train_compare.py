"""
第 3 章　章末專案：NumPy 手刻 DNN vs PyTorch 對照驗證
========================================================

做什麼
------
1. 用同一份資料、同一組初始權重，分別跑手刻 NumPy 版和 PyTorch 版
2. 逐層比對兩邊算出來的梯度，證明它們**完全一樣**
3. 畫出兩條訓練曲線，看它們幾乎重疊
4. 額外做一個學習率實驗，親眼看 lr 太大/太小會怎樣

為什麼值得做
------------
做完這個專案，`loss.backward()` 對你來說就不再是黑盒子。
你會有一個很紮實的信心：我知道它在做什麼，因為我自己算過一次，數字一模一樣。

執行
----
    python ch03_dnn/project/train_compare.py
    python ch03_dnn/project/train_compare.py --epochs 2000 --plot
    python ch03_dnn/project/train_compare.py --lr-experiment
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from ch03_dnn.src.dnn_numpy import MLP as NumpyMLP, make_spiral
from common import set_seed


# ─────────────────────────────────────────────────────────
# 第一部分：梯度逐層比對
# ─────────────────────────────────────────────────────────
def compare_gradients():
    """把 NumPy 模型的權重複製到 PyTorch 模型，跑一次前向 + 反向，比對梯度。"""
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("需要 PyTorch 才能做這個比對：pip install torch")
        return

    print("=" * 62)
    print(" 第一部分　梯度逐層比對")
    print("=" * 62)

    set_seed(42)
    X_np, y_np = make_spiral(n_per_class=50)

    # 建 NumPy 模型
    np_model = NumpyMLP([2, 16, 16, 3], seed=42)

    # 建 PyTorch 模型，並把權重複製過去，確保起點完全相同
    torch_model = nn.Sequential(
        nn.Linear(2, 16), nn.ReLU(),
        nn.Linear(16, 16), nn.ReLU(),
        nn.Linear(16, 3),
    )
    np_linears = [l for l in np_model.layers if hasattr(l, "W")]
    torch_linears = [m for m in torch_model if isinstance(m, nn.Linear)]

    with torch.no_grad():
        for np_l, t_l in zip(np_linears, torch_linears):
            # PyTorch 的 weight 形狀是 (out, in)，NumPy 版是 (in, out)，要轉置
            t_l.weight.copy_(torch.tensor(np_l.W.T, dtype=torch.float32))
            t_l.bias.copy_(torch.tensor(np_l.b, dtype=torch.float32))
    print("  已將 NumPy 模型的權重複製到 PyTorch 模型，兩邊起點完全相同\n")

    # ── NumPy：前向 + 反向 ──
    logits_np = np_model.forward(X_np)
    loss_np = np_model.criterion.forward(logits_np, y_np)
    np_model.backward()

    # ── PyTorch：前向 + 反向 ──
    X_t = torch.tensor(X_np, dtype=torch.float32)
    y_t = torch.tensor(y_np, dtype=torch.long)
    logits_t = torch_model(X_t)
    loss_t = nn.CrossEntropyLoss()(logits_t, y_t)
    loss_t.backward()

    print(f"  loss   NumPy {loss_np:.8f}   PyTorch {loss_t.item():.8f}")
    print(f"         差距 {abs(loss_np - loss_t.item()):.2e}\n")

    print(f"  {'層':<10}{'參數':<8}{'NumPy 梯度範數':<18}{'PyTorch 梯度範數':<20}{'最大差距':<12}")
    print("  " + "─" * 68)

    all_ok = True
    for i, (np_l, t_l) in enumerate(zip(np_linears, torch_linears)):
        # weight：注意轉置
        gw_np, gw_t = np_l.dW.T, t_l.weight.grad.numpy()
        gb_np, gb_t = np_l.db, t_l.bias.grad.numpy()

        for pname, g_np, g_t in [("weight", gw_np, gw_t), ("bias", gb_np, gb_t)]:
            diff = np.max(np.abs(g_np - g_t))
            all_ok &= diff < 1e-4
            print(f"  Linear{i:<4}{pname:<8}{np.linalg.norm(g_np):<18.8f}"
                  f"{np.linalg.norm(g_t):<20.8f}{diff:<12.2e}")

    print("\n  " + ("全部一致（誤差來自 float32 vs float64，不是演算法差異）"
                    if all_ok else "有落差，請檢查實作"))
    print("""
  這代表什麼
  ──────────
  你在 backprop_manual.py 手算的那四站，
  和 PyTorch 的 autograd 引擎做的事情，是同一件事。

  loss.backward() 不是黑盒子，它只是把鏈鎖法則自動化。
""")


# ─────────────────────────────────────────────────────────
# 第二部分：訓練曲線對照
# ─────────────────────────────────────────────────────────
def compare_training(epochs=1000, lr=0.5, plot=False):
    print("=" * 62)
    print(" 第二部分　訓練曲線對照")
    print("=" * 62)

    from ch03_dnn.src.dnn_numpy import train as train_np
    print("\n[NumPy 手刻版]")
    _, hist_np = train_np(epochs=epochs, lr=lr, verbose=True)

    try:
        from ch03_dnn.src.dnn_torch import train as train_torch
        print("\n[PyTorch 版]")
        _, hist_torch = train_torch(epochs=epochs, lr=lr, verbose=True)
    except ImportError:
        print("（沒裝 torch，跳過）")
        return

    print("=" * 62)
    print(f"  最終結果   NumPy  loss {hist_np[-1][0]:.4f}  acc {hist_np[-1][1]:.2%}")
    print(f"             Torch  loss {hist_torch[-1][0]:.4f}  acc {hist_torch[-1][1]:.2%}")
    print("=" * 62)

    if plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            axes[0].plot([h[0] for h in hist_np], label="NumPy (from scratch)")
            axes[0].plot([h[0] for h in hist_torch], "--", label="PyTorch")
            axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend()
            axes[1].plot([h[1] for h in hist_np], label="NumPy (from scratch)")
            axes[1].plot([h[1] for h in hist_torch], "--", label="PyTorch")
            axes[1].set_title("Accuracy"); axes[1].set_xlabel("epoch"); axes[1].legend()
            plt.tight_layout()
            out = Path(__file__).parent / "training_curve.png"
            plt.savefig(out, dpi=120)
            print(f"\n  訓練曲線已存到 {out}")
        except ImportError:
            print("\n（沒裝 matplotlib，跳過畫圖）")


# ─────────────────────────────────────────────────────────
# 第三部分：學習率實驗
# ─────────────────────────────────────────────────────────
def lr_experiment():
    """3.3.2 說 lr 太大會震盪、太小走很久。親眼看一次。"""
    print("=" * 62)
    print(" 第三部分　學習率實驗")
    print("=" * 62)
    print("  用 f(w) = (w-3)^2 示範，最低點在 w=3，起點 w=0\n")

    for lr in [0.01, 0.1, 0.9, 1.01]:
        w, path = 0.0, [0.0]
        for _ in range(30):
            w = w - lr * 2 * (w - 3)
            path.append(w)
            if abs(w) > 1e6:
                break

        final = path[-1]
        if abs(final) > 1e6:
            verdict = "發散！loss 直接飛掉，這就是 lr 太大"
        elif abs(final - 3) < 0.01:
            verdict = "順利收斂"
        else:
            verdict = f"還在路上（30 步只走到 {final:.3f}），lr 太小"

        print(f"  lr={lr:<6} 30 步後 w={final:>12.4f}   {verdict}")

    print("""
  結論
  ────
  lr 是整個訓練最重要的超參數，沒有之一。
  太小：訓練慢到讓你懷疑人生，還可能卡在局部最小值
  太大：loss 震盪甚至變成 NaN
  剛好：穩定往下降

  實務起手值
    從零訓練小模型   1e-3 ~ 1e-2  (Adam)
    微調預訓練模型   1e-5 ~ 5e-5  (第 12 章 LoRA 可以到 1e-4 ~ 3e-4)

  為什麼微調要用小這麼多的 lr？
  因為預訓練模型已經在一個很好的位置了，你用大步伐會把它踢出去。
  這件事第 12 章會再講一次。
""")


def main():
    ap = argparse.ArgumentParser(description="第 3 章章末專案")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--plot", action="store_true", help="畫訓練曲線")
    ap.add_argument("--lr-experiment", action="store_true", help="只跑學習率實驗")
    ap.add_argument("--skip-grad-check", action="store_true")
    args = ap.parse_args()

    if args.lr_experiment:
        lr_experiment()
        return

    if not args.skip_grad_check:
        compare_gradients()
    compare_training(args.epochs, args.lr, args.plot)
    lr_experiment()


if __name__ == "__main__":
    main()

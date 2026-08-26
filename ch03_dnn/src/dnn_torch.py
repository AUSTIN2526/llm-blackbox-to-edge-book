"""
3.5.2　用 PyTorch 改寫

同一個任務、同一個網路結構、同一個訓練流程。
差別只在於：反向傳播不用自己寫了。

執行：
    python -m ch03_dnn.src.dnn_torch
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from common import get_device, set_seed
from .dnn_numpy import make_spiral


def build_model(hidden=64):
    import torch.nn as nn

    # 寫法一：nn.Sequential，最短
    return nn.Sequential(
        nn.Linear(2, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 3),
    )


# 寫法二：繼承 nn.Module。之後所有模型都是這個形狀。
#
# 對照第 2 章 2.3.3 ~ 2.3.5：
#     繼承 nn.Module    -> class MLP(nn.Module)
#     呼叫父類別建構子  -> super().__init__()
#     覆寫 forward      -> def forward(self, x)
#     用 model(x) 呼叫  -> 走的是 nn.Module.__call__
#
# 寫成函式是為了讓沒裝 torch 的人也能 import 這個檔案。
def build_model_oop(hidden=64):
    import torch.nn as nn

    class MLP(nn.Module):
        def __init__(self, hidden):
            super().__init__()                 # 沒寫這行，model.parameters() 會是空的
            self.fc1 = nn.Linear(2, hidden)
            self.fc2 = nn.Linear(hidden, hidden)
            self.fc3 = nn.Linear(hidden, 3)
            self.act = nn.ReLU()

        def forward(self, x):
            x = self.act(self.fc1(x))
            x = self.act(self.fc2(x))
            return self.fc3(x)                 # 最後一層不要接 Softmax

    return MLP(hidden)


def train(epochs=1000, lr=0.5, hidden=64, verbose=True):
    import torch
    import torch.nn as nn

    set_seed(42)
    device = get_device()

    X_np, y_np = make_spiral()
    X = torch.tensor(X_np, dtype=torch.float32, device=device)
    y = torch.tensor(y_np, dtype=torch.long, device=device)

    model = build_model(hidden).to(device)
    criterion = nn.CrossEntropyLoss()          # 內含 Softmax，不要自己再做一次
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    if verbose:
        n = sum(p.numel() for p in model.parameters())
        print(f"  裝置 {device}，模型 {n:,} 個參數\n")
        print(f"  {'epoch':<8}{'loss':<12}{'accuracy':<10}")

    history = []
    for epoch in range(epochs + 1):
        # ── 訓練四步，之後每一章都是這四步 ──────────
        optimizer.zero_grad()        # 1. 清掉上一輪的梯度（.grad 是累加的）
        logits = model(X)            # 2. 前向傳播（走 __call__，不是 forward）
        loss = criterion(logits, y)  # 3. 算損失
        loss.backward()              # 4. 反向傳播（3.4 手算的那些，它全自動跑完）
        optimizer.step()             #    更新參數（w = w - lr * grad）

        with torch.no_grad():
            acc = (logits.argmax(1) == y).float().mean().item()
        history.append((loss.item(), acc))

        if verbose and epoch % 200 == 0:
            print(f"  {epoch:<8}{loss.item():<12.4f}{acc:<10.2%}")

    if verbose:
        print(f"""
  結果跟純 NumPy 版本幾乎一樣，但程式碼短了一半。

  對照表
  ┌────────────────────────┬──────────────────────────────┐
  │ NumPy 版（你自己寫的） │ PyTorch 版                   │
  ├────────────────────────┼──────────────────────────────┤
  │ class Linear           │ nn.Linear                    │
  │ class ReLU             │ nn.ReLU                      │
  │ SoftmaxCrossEntropy    │ nn.CrossEntropyLoss          │
  │ model.forward(X)       │ model(X)                     │
  │ model.backward()       │ loss.backward()   <- 最大差別 │
  │ model.step(lr)         │ optimizer.step()             │
  │ （不用清梯度）         │ optimizer.zero_grad() <- 新增 │
  └────────────────────────┴──────────────────────────────┘

  兩個新手最常踩的坑
    1. 忘記 optimizer.zero_grad()
       PyTorch 的 .grad 是累加的（這是為了支援梯度累積這種技巧）。
       忘記清掉，梯度會越滾越大，loss 直接飛掉。
    2. 在模型最後又自己加了一個 Softmax
       nn.CrossEntropyLoss 內部已經做了。做兩次會讓梯度變很小，訓練變超慢。
""")
    return model, history


if __name__ == "__main__":
    train()

"""
4.6　順便看一眼影像 CNN，從 LeNet 到 ResNet

重點不是這些模型本身，而是**殘差連接**這個東西。
它在這本書裡會出現四次：
    第 4 章  ResNet 的 x + F(x)
    第 5 章  LSTM 的 C_t = f*C_{t-1} + i*g
    第 7 章  Transformer Block 的 x = x + Attention(x)
    第 12 章 LoRA 的 W = W0 + BA

看到「把輸入直接加到輸出上」，就知道是在幫梯度鋪路。
"""
import torch
import torch.nn as nn


class LeNet(nn.Module):
    """1998 年，手寫數字辨識。整個 CNN 的祖師爺。"""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),   # 28x28 -> 28x28
            nn.ReLU(),
            nn.MaxPool2d(2),                              # -> 14x14
            nn.Conv2d(6, 16, kernel_size=5),              # -> 10x10
            nn.ReLU(),
            nn.MaxPool2d(2),                              # -> 5x5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
            nn.Linear(120, 84), nn.ReLU(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ResidualBlock(nn.Module):
    """殘差塊。這一章最重要的東西，沒有之一。

    公式：
        y = ReLU(x + F(x))

    那個加號讓梯度多了一條直達的路：
        d(x + F(x))/dx = 1 + dF/dx
                         ^^^
                         這個 1 保證梯度至少有一條路可以原封不動傳回去

    沒有它，你根本堆不到 50 層，更別說 152 層。
    """

    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.block(x))    # <- 就是這個加號


class MiniResNet(nn.Module):
    """一個很小的 ResNet，用來示範殘差塊怎麼堆。"""

    def __init__(self, num_classes=10, channels=32, n_blocks=4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(channels) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, num_classes),
        )

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


def gradient_flow_demo():
    """親眼看殘差連接對梯度的影響。"""
    torch.manual_seed(0)
    depth = 30

    # 沒有殘差的深層網路
    plain = nn.Sequential(*[
        nn.Sequential(nn.Linear(32, 32), nn.Sigmoid()) for _ in range(depth)
    ])

    class ResMLP(nn.Module):
        def __init__(self, depth):
            super().__init__()
            self.layers = nn.ModuleList([
                nn.Sequential(nn.Linear(32, 32), nn.Sigmoid()) for _ in range(depth)
            ])

        def forward(self, x):
            for layer in self.layers:
                x = x + layer(x)          # <- 唯一的差別
            return x

    res = ResMLP(depth)

    x = torch.randn(8, 32)
    for name, model in [("沒有殘差", plain), ("有殘差", res)]:
        model.zero_grad()
        model(x).sum().backward()

        first = list(model.parameters())[0]
        last = list(model.parameters())[-2]
        print(f"  {name:<10} 第一層梯度範數 {first.grad.norm():.3e}   "
              f"最後一層 {last.grad.norm():.3e}")

    print("""
  差了好幾個數量級。沒有殘差的那個網路，第一層根本收不到訊號。

  這就是為什麼 2015 年 ResNet 一出來，深度就從 22 層直接跳到 152 層。
  一個加號，改變了整個深度學習。
""")


if __name__ == "__main__":
    print("── 模型參數量 " + "─" * 44)
    for name, model in [("LeNet", LeNet()), ("MiniResNet", MiniResNet())]:
        n = sum(p.numel() for p in model.parameters())
        print(f"  {name:<14}{n:>12,} 參數")

    print("\n── 殘差連接對梯度的影響 " + "─" * 34)
    gradient_flow_demo()

# 第 3 章　深度神經網路：從一顆神經元開始蓋起

對應書中 3.1 ~ 3.6。

## 這一章的目標

跑完之後，你看到 `loss.backward()` 不會再有「它跑了，但我不知道它在跑什麼」的感覺。

## 內容

```
ch03_dnn/
├── notebooks/ch03_教學.ipynb
├── src/
│   ├── neuron.py          # 3.1 一顆神經元、一整層
│   ├── activations.py     # 3.2 五種激活函數，含手刻與微分
│   ├── losses.py          # 3.3 MSE / CrossEntropy，含手算
│   ├── backprop_manual.py # 3.4 手算反向傳播，逐步印出每個梯度
│   ├── dnn_numpy.py       # 3.5.1 純 NumPy 蓋一個完整 DNN
│   └── dnn_torch.py       # 3.5.2 用 PyTorch 改寫同一件事
└── project/
    └── train_compare.py   # 章末專案：NumPy vs PyTorch 對照訓練
```

## 執行

```bash
python -m ch03_dnn.src.backprop_manual          # 手算梯度，逐步印出
python -m ch03_dnn.src.dnn_numpy                # 純 NumPy 訓練
python -m ch03_dnn.src.dnn_torch                # PyTorch 訓練
python ch03_dnn/project/train_compare.py        # 兩邊梯度逐一比對
```

## 最重要的一句話

> 反向傳播不是魔法，它就是鏈鎖法則，一層一層往回乘。
> 你在 project/ 裡會看到手算的梯度和 PyTorch 算的梯度**小數點後六位都一樣**。

---

## 驗收

讀完這一章、跑完專案之後，做一次 [習題.md](習題.md)。
題目附提示與解答，標示 **【動手】** 的請實際跑程式驗證。

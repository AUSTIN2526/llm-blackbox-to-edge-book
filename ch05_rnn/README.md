# 第 5 章　循環神經網路：讓模型長出記憶

對應書中 5.1 ~ 5.5。

## 內容

```
ch05_rnn/
├── notebooks/ch05_教學.ipynb
├── src/
│   ├── rnn_manual.py       # 5.1.3~5.1.4 手算時間步，看記憶被稀釋
│   ├── rnn_scratch.py      # 純 PyTorch tensor 手刻 RNN / LSTM / GRU cell
│   ├── gradient_vanish.py  # 5.2.1 連乘的詛咒，實測梯度消失
│   ├── packed.py           # 5.3.3 變長序列與 pack_padded_sequence
│   └── models.py           # 5.3.4 完整的情感分類模型（RNN/LSTM/GRU 三選一）
└── project/
    └── rnn_compare.py      # 章末專案：三種 RNN 的公平比較
```

## 執行

```bash
python -m ch05_rnn.src.rnn_manual          # 手算 h1、h2，跟書上對答案
python -m ch05_rnn.src.gradient_vanish     # 親眼看梯度消失
python -m ch05_rnn.src.packed              # pack_padded_sequence 到底做了什麼
python ch05_rnn/project/rnn_compare.py     # RNN vs LSTM vs GRU
```

## 這一章最重要的一句話

> LSTM 的 `C_t = f⊙C_{t-1} + i⊙g` 裡那個加號，
> 跟第 4 章 ResNet 的 `x + F(x)`、第 7 章 Transformer 的 `x = x + Attention(x)`，
> 是**同一個東西**：給梯度一條不被連乘吃掉的路。

---

## 驗收

讀完這一章、跑完專案之後，做一次 [習題.md](習題.md)。
題目附提示與解答，標示 **【動手】** 的請實際跑程式驗證。

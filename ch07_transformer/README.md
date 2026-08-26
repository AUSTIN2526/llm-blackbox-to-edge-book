# 第 7 章　Transformer：現代大型語言模型的地基

對應書中 7.1 ~ 7.9。**這是全書最重要的一章。**

## 內容

```
ch07_transformer/
├── notebooks/ch07_教學.ipynb
├── src/
│   ├── attention.py        # 7.2 Self-Attention 完整拆解 + 手算驗證
│   ├── multihead.py        # 7.3 Multi-Head，形狀怎麼變
│   ├── positional.py       # 7.4 三種位置編碼：正弦、學習式、RoPE
│   ├── blocks.py           # 7.5~7.6 FFN、殘差、LayerNorm、Pre/Post-LN
│   ├── masks.py            # 7.6.2~7.6.3 三種 Mask 一次講清楚
│   └── transformer.py      # 7.6.4 從零組一個完整 Transformer
└── project/
    └── build_transformer.py  # 章末專案：訓練 + 注意力視覺化 + 消融實驗
```

## 執行

```bash
python -m ch07_transformer.src.attention      # 手算 Self-Attention，跟書上對答案
python -m ch07_transformer.src.masks          # 三種 Mask 視覺化
python -m ch07_transformer.src.positional     # 正弦編碼 vs RoPE
python ch07_transformer/project/build_transformer.py train
python ch07_transformer/project/build_transformer.py ablation   # 拿掉某個零件會怎樣
```

## 一句話總結

> $\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$
>
> 這條式子跟第 6 章的一模一樣，差別只在於 Q、K、V 全部來自同一句話。

---

## 驗收

讀完這一章、跑完專案之後，做一次 [習題.md](習題.md)。
題目附提示與解答，標示 **【動手】** 的請實際跑程式驗證。

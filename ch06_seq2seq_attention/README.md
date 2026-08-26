# 第 6 章　Seq2Seq 與 Attention：讓模型學會回頭看

對應書中 6.1 ~ 6.6。

## 內容

```
ch06_seq2seq_attention/
├── notebooks/ch06_教學.ipynb
├── src/
│   ├── seq2seq.py         # 6.1 Encoder / Decoder / teacher forcing
│   ├── decoding.py        # 6.2 Greedy / Beam Search / Sampling / top-k / top-p
│   ├── attention.py       # 6.3~6.4 三種對齊分數 + Q/K/V 手算與實作
│   ├── seq2seq_attn.py    # 帶 Attention 的完整 Seq2Seq
│   └── data.py            # 迷你翻譯資料集（數字轉英文）
└── project/
    └── translator.py      # 章末專案：可訓練 + 可推論 + 注意力熱力圖
```

## 執行

```bash
python -m ch06_seq2seq_attention.src.attention      # Q/K/V 手算，跟書上對答案
python -m ch06_seq2seq_attention.src.decoding       # 五種解碼策略對照
python ch06_seq2seq_attention/project/translator.py train
python ch06_seq2seq_attention/project/translator.py translate --text "3 1 4"
python ch06_seq2seq_attention/project/translator.py attention --text "3 1 4"
```

## 這一章最重要的兩件事

1. **資訊瓶頸**：一個 context vector 裝不下一整句話。
2. **Attention 的本質是查字典**：用 Q 去比對每個 K，得到權重，再去加權平均 V。
   這條 `softmax(QK^T/√d)V` 到了第 7 章一個字都不會變，只是 Q/K/V 全部來自同一句話。

---

## 驗收

讀完這一章、跑完專案之後，做一次 [習題.md](習題.md)。
題目附提示與解答，標示 **【動手】** 的請實際跑程式驗證。

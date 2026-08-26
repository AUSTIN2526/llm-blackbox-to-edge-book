# 第 9 章　斷詞與詞嵌入：文字究竟怎麼變成數字

對應書中 9.1 ~ 9.7。

## 內容

```
ch09_tokenizer_embedding/
├── notebooks/ch09_教學.ipynb
├── src/
│   ├── bpe_scratch.py       # 9.2.1 從零實作 BPE，含書上的合併過程
│   ├── wordpiece.py         # 9.2.2 WordPiece 的評分標準
│   ├── tokenizer_play.py    # 9.3.1 實際玩一次，含各種踩雷示範
│   ├── train_tokenizer.py   # 9.3.2 訓練自己的 tokenizer
│   ├── embedding.py         # 9.4 Embedding 就是一張表
│   └── sentence_vector.py   # 9.5 怎麼正確取句向量（最多人做錯的地方）
└── project/
    └── semantic_search.py   # 章末專案：自製 tokenizer + 迷你向量搜尋引擎
```

## 執行

```bash
python -m ch09_tokenizer_embedding.src.bpe_scratch       # 手刻 BPE
python -m ch09_tokenizer_embedding.src.tokenizer_play    # 各種踩雷示範
python -m ch09_tokenizer_embedding.src.sentence_vector   # 四種取句向量的方法比較
python ch09_tokenizer_embedding/project/semantic_search.py build
python ch09_tokenizer_embedding/project/semantic_search.py search --q "怎麼微調模型"
```

## 這一章會回答的問題

- 為什麼 GPT 算數學會出錯？（`1234` 被切成 `12` + `34`）
- 為什麼中文比英文貴？（同樣的意思，token 數多兩三倍）
- `##ing` 那兩個井字號是什麼意思？
- 為什麼直接拿 `[CLS]` 當句向量效果很差？

---

## 驗收

讀完這一章、跑完專案之後，做一次 [習題.md](習題.md)。
題目附提示與解答，標示 **【動手】** 的請實際跑程式驗證。

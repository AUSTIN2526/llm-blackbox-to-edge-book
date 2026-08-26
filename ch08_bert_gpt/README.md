# 第 8 章　BERT 與 GPT：從論文走進原始碼

對應書中 8.1 ~ 8.7。

## 內容

```
ch08_bert_gpt/
├── notebooks/ch08_教學.ipynb
├── src/
│   ├── source_reader.py    # 8.1.1 / 8.6 讀原始碼的方法論（工具化）
│   ├── bert_anatomy.py     # 8.2 逐層拆解 BertModel + 手算驗證
│   ├── gpt2_anatomy.py     # 8.4 拆解 GPT2Model：Conv1D、KV Cache、generate
│   ├── kv_cache.py         # 8.4.4 KV Cache 從零實作 + 效能實測
│   └── generate_scratch.py # 8.4.5 自己寫一次 generate()
└── project/
    └── hf_dissector.py     # 章末專案：HF 原始碼解剖工具箱
```

## 執行

```bash
python -m ch08_bert_gpt.src.source_reader  --model bert-base-uncased
python -m ch08_bert_gpt.src.bert_anatomy                    # 手算 vs HF 比對
python -m ch08_bert_gpt.src.kv_cache                        # KV Cache 快多少
python ch08_bert_gpt/project/hf_dissector.py bert
python ch08_bert_gpt/project/hf_dissector.py gpt2 --show-source
```

> 需要網路下載模型。連不上可以設 `export HF_ENDPOINT=https://hf-mirror.com`

## 這一章的核心方法論

> **你電腦裡那份原始碼永遠是對的，網路上那份不一定。**
>
> 用 `inspect.getsource()` 直接印出你正在跑的那一份，不用開瀏覽器、不用怕看錯版本。

---

## 驗收

讀完這一章、跑完專案之後，做一次 [習題.md](習題.md)。
題目附提示與解答，標示 **【動手】** 的請實際跑程式驗證。

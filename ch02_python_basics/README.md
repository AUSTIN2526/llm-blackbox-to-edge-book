# 第 2 章　Python 基礎：只學你之後真的會用到的那些

對應書中 2.1 ~ 2.5。

## 為什麼這一章只講這些

這一章不是 Python 教科書。裡面每一個主題，都是為了讓你在第 3 章之後看得懂
`nn.Module`、`model(x)`、`DataLoader` 而挑出來的。

| 這一章教的 | 之後在哪裡用到 |
|---|---|
| `class` / `__init__` | `class MyModel(nn.Module)`（第 3 章起，每一章）|
| 繼承與 `super()` | `super().__init__()`（每一個模型都要寫）|
| `__call__` | 為什麼 `model(x)` 可以直接呼叫（第 3 章）|
| `*args` / `**kwargs` | `model(**inputs)`（第 8 章 HF 慣用寫法）|
| 生成器 `yield` | `DataLoader` 怎麼一批一批餵資料（第 4 章起）|
| 推導式 | 幾乎每一段資料前處理 |
| `with` / 例外處理 | 讀檔、抓 OOM 錯誤 |

## 內容

```
ch02_python_basics/
├── notebooks/ch02_教學.ipynb
├── src/
│   ├── basics.py            # 2.1 語法、型態、f-string
│   ├── containers.py        # 2.2 四種容器與推導式
│   ├── oop.py               # 2.3 class、繼承、__call__（重點）
│   └── dataflow.py          # 2.4 例外、檔案、生成器、裝飾器
└── project/
    └── mini_pipeline.py     # 章末專案：迷你資料前處理流水線
```

## 執行

```bash
python -m ch02_python_basics.src.oop
python -m ch02_python_basics.src.dataflow
python ch02_python_basics/project/mini_pipeline.py --demo
```

---

## 驗收

讀完這一章、跑完專案之後，做一次 [習題.md](習題.md)。
題目附提示與解答，標示 **【動手】** 的請實際跑程式驗證。

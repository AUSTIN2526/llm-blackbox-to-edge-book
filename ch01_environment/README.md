# 第 1 章　安裝 Python 與 pip，建立你的 AI 實驗室

對應書中 1.1 ~ 1.4。

## 內容

```
ch01_environment/
├── notebooks/
│   └── ch01_教學.ipynb          # 一格一格跑，含環境驗證
├── src/
│   ├── env_report.py            # 環境資訊收集
│   ├── why_python.py            # 1.1.2 Python 慢，憑什麼撐起 AI
│   └── first_pipeline.py        # 第一次跑 transformers pipeline
└── project/
    └── lab_report.py            # 章末專案：環境健檢報告產生器
```

## 快速執行

```bash
python -m ch01_environment.src.why_python        # 看向量化快多少倍
python -m ch01_environment.src.first_pipeline    # AI 實驗室開幕
python ch01_environment/project/lab_report.py    # 產出 Markdown 報告
```

## 這一章你會確認的事

- Python 版本、pip、venv 都能動
- PyTorch 裝好了，而且看得到（或看不到）GPU
- `from transformers import pipeline` 這一行真的能跑出結果
- 為什麼「能不自己寫迴圈，就不要自己寫迴圈」

---

## 驗收

讀完這一章、跑完專案之後，做一次 [習題.md](習題.md)。
題目附提示與解答，標示 **【動手】** 的請實際跑程式驗證。

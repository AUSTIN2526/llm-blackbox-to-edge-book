# 從零開始讀懂大型語言模型｜書籍配套程式碼

> 本 Repository 是《從零開始讀懂大型語言模型》全 12 章的完整配套程式碼。
> 書中出現的是精簡片段，這裡是**可以直接跑起來**的完整版本。

---

## 這個專案長什麼樣子

每一章都是一個獨立資料夾，資料夾裡固定有三樣東西：

| 資料夾 | 用途 | 你該怎麼用 |
|---|---|---|
| `notebooks/` | **教學用 Jupyter Notebook**，一格一格跑，中間穿插講解 | 第一次學這一章，從這裡開始 |
| `src/` | **正式的 `.py` 實作模組**，可以被 import、可以直接 `python -m` 執行 | 想抄到自己專案裡用，複製這裡 |
| `project/` | **章末專案實作**，一個完整可交付的小專案 | 學完想驗收自己會不會，做這個 |
| `習題.md` | **習題與解答**，附提示，標示【動手】的要實際跑 | 想確認自己真的懂了 |

```
llm-book-code/
├── setup_check.py              # 環境健康檢查
├── run_all.py                  # ★ 一鍵煙霧測試，確認全書程式都跑得起來
├── 學習地圖.md                  # 主線索引、學習路線、問題對照表
├── 速查表.md                    # ★ 公式 / 形狀 / API / 超參數 / 除錯
├── common/                     # 全書共用工具（隨機種子、裝置偵測、計時）
├── ch01_environment/           # 第 1 章　安裝 Python 與 pip，建立你的 AI 實驗室
├── ch02_python_basics/         # 第 2 章　Python 基礎
├── ch03_dnn/                   # 第 3 章　深度神經網路
├── ch04_cnn/                   # 第 4 章　卷積神經網路
├── ch05_rnn/                   # 第 5 章　循環神經網路
├── ch06_seq2seq_attention/     # 第 6 章　Seq2Seq 與 Attention
├── ch07_transformer/           # 第 7 章　Transformer
├── ch08_bert_gpt/              # 第 8 章　BERT 與 GPT
├── ch09_tokenizer_embedding/   # 第 9 章　斷詞與詞嵌入
├── ch10_modern_llm/            # 第 10 章　現代大型語言模型
├── ch11_alignment/             # 第 11 章　對齊
└── ch12_lora/                  # 第 12 章　LoRA
```

---

## 五分鐘啟動

```bash
# 1. 建立虛擬環境（第 1 章講過的那個「開一個房間」）
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. 裝套件（推薦這個方式，之後 import 不用改 sys.path）
pip install -e ".[all]"
#   只想跑第 1~7 章：pip install -e .
#   加上 HF 模型：   pip install -e ".[hf]"
#   加上微調工具：   pip install -e ".[finetune]"
#   或用傳統方式：   pip install -r requirements.txt

# 3. 健康檢查（會印出 PyTorch 版本、有沒有 GPU）
python setup_check.py

# 4. ★ 煙霧測試，確認全書程式都跑得起來
python run_all.py

# 5. 打開 Notebook
jupyter lab
```

> `pip install -e .` 會把每一章註冊成 package，
> 之後 `from ch07_transformer.src.attention import ...` 在任何目錄下都能用。

沒有 GPU 也沒關係。第 1 到 9 章全部可以在 CPU 上跑完，第 10 到 12 章我都準備了 `--tiny` 模式，用極小的模型跑通流程。

---

## 學習地圖

完整的主線索引、四條學習路線、「遇到問題該翻哪一章」對照表，見 [學習地圖.md](學習地圖.md)。

## 建議的學習路線

**路線 A｜完全新手（照書順序）**
`ch01 → ch02 → ch03 → ch04 → ch05 → ch06 → ch07 → ch08 → ch09 → ch10 → ch11 → ch12`

**路線 B｜已經會 Python，只想懂 LLM**
`ch03（複習梯度）→ ch06（Attention）→ ch07（Transformer）→ ch09（Tokenizer）→ ch10 → ch12`

**路線 C｜只想馬上微調一個模型**
`ch12 → 卡住再回頭查 ch07 / ch09`

---

## 每章的專案一覽

| 章 | 章末專案 | 產出 |
|---|---|---|
| 1 | 環境健檢報告產生器 | 一份 Markdown 環境報告 |
| 2 | 迷你資料前處理流水線 | 可串接的 pipeline 工具 |
| 3 | 純 NumPy 手刻 DNN vs PyTorch 對照 | 訓練曲線 + 梯度驗證 |
| 4 | TextCNN 情感分類器 | 可預測的分類模型 |
| 5 | LSTM／GRU 情感分類器（含變長序列） | 三種 RNN 的公平比較 |
| 6 | 帶 Attention 的 Seq2Seq 翻譯器 | 注意力熱力圖 |
| 7 | 從零蓋一個 Transformer（Encoder + Decoder） | 可訓練的完整模型 |
| 8 | HF 原始碼解剖工具箱 | 手算結果 vs HF 輸出比對 |
| 9 | 訓練自己的 BPE Tokenizer + 迷你向量搜尋 | 自製 tokenizer + 語意搜尋 |
| 10 | 手刻 RMSNorm / SwiGLU / RoPE / GQA 並蓋一個 Mini-LLaMA | 現代架構模型 |
| 11 | 獎勵模型 + DPO 完整訓練迴圈 | 對齊前後的輸出比較 |
| 12 | 從零 LoRA + PEFT 實戰 + 合併部署 | 可上線的 LoRA adapter |

---

## 常見問題

**Q：跑到一半說 CUDA out of memory？**
把 `--batch-size` 調小，或加 `--tiny`。第 12 章另外提供 `--load-in-4bit`。

**Q：下載 Hugging Face 模型很慢？**
設定鏡像站：`export HF_ENDPOINT=https://hf-mirror.com`

**Q：Notebook 裡 import 不到 `common`？**
每本 Notebook 開頭都有一格 `sys.path` 設定，記得從第一格開始跑。

---

## 驗收與練習

| 想做什麼 | 去哪裡 |
|---|---|
| 確認環境沒問題 | `python setup_check.py` |
| 確認全書程式都能跑 | `python run_all.py`（加 `--with-hf` 連下載模型的一起跑）|
| 只測某幾章 | `python run_all.py --ch 3 7 10` |
| 查公式 / API / 超參數 | [速查表.md](速查表.md) |
| 找主線、學習路線 | [學習地圖.md](學習地圖.md) |
| 檢驗自己懂了沒 | 各章的 `習題.md` |

---

## 授權

程式碼採 [MIT License](LICENSE)，可自由用於學習與商業專案。
書籍內文、圖表與文字內容之著作權仍屬作者所有。

# 第 12 章　LoRA：讓一張顯示卡也能微調大模型

對應書中 12.1 ~ 12.6。全書最後一章，也是最實用的一章。

## 內容

```
ch12_lora/
├── notebooks/ch12_教學.ipynb
├── src/
│   ├── memory_math.py     # 12.1 全參數微調到底要多少記憶體
│   ├── lora_scratch.py    # 12.2 從零手刻 LoRA，含梯度驗證
│   ├── inject.py          # 12.2.4 把 LoRA 注入任意模型（不用 PEFT）
│   ├── hyperparams.py     # 12.3 r、alpha、target_modules 怎麼選
│   ├── qlora.py           # 12.3.4 QLoRA 的三個技術
│   └── merge.py           # 12.4.4 合併權重與部署
└── project/
    └── finetune.py        # 章末專案：資料準備 → 訓練 → 評估 → 合併 → 部署
```

## 執行

```bash
python -m ch12_lora.src.memory_math          # 算清楚為什麼你的卡不夠
python -m ch12_lora.src.lora_scratch         # 手刻 LoRA + 梯度驗證
python -m ch12_lora.src.hyperparams          # r / alpha 怎麼選
python ch12_lora/project/finetune.py scratch # 用自己寫的 LoRA 訓練
python ch12_lora/project/finetune.py peft    # 用 PEFT 訓練真實模型
python ch12_lora/project/finetune.py merge
```

## 一句話總結

> `W = W₀ + BA`
>
> 這個加號，就是第 4 章 ResNet、第 5 章 LSTM、第 7 章 Transformer 用過的同一個加號。
> **本書第四次，也是最後一次。**

---

## 驗收

讀完這一章、跑完專案之後，做一次 [習題.md](習題.md)。
題目附提示與解答，標示 **【動手】** 的請實際跑程式驗證。

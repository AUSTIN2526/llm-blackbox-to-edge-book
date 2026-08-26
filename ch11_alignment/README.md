# 第 11 章　對齊：從會接話到會聽話

對應書中 11.1 ~ 11.6。

## 這一章在解決什麼問題

預訓練完的模型只會「接話」。你給它「今天天氣」，它會接「很好，適合出遊」。
但你要的是一個**會聽話**的助理。這中間差了兩個階段。

```
預訓練（學會語言）→ SFT（學會回答格式）→ RLHF/DPO（學會什麼叫好）
   幾百萬美元          幾千美元              幾萬美元
```

## 內容

```
ch11_alignment/
├── notebooks/ch11_教學.ipynb
├── src/
│   ├── three_stages.py     # 11.1 三個階段的成本、產出、資料格式
│   ├── sft.py              # 11.2.1 SFT 完整實作（含 loss mask 的坑）
│   ├── reward_model.py     # 11.2.2 獎勵模型：把人類喜好變成數字
│   ├── ppo_math.py         # 11.3 PPO 完整數學與四階段流程
│   ├── dpo.py              # 11.4 DPO：把強化學習整個拿掉
│   └── grpo.py             # 11.5.1 GRPO、RLAIF 與其他路線
└── project/
    └── align_pipeline.py   # 章末專案：SFT → RM → DPO 完整跑一次
```

## 執行

```bash
python -m ch11_alignment.src.three_stages     # 三階段全貌
python -m ch11_alignment.src.reward_model     # 獎勵模型手算 loss
python -m ch11_alignment.src.dpo              # DPO 的推導與實作
python ch11_alignment/project/align_pipeline.py all      # 完整跑一次
python ch11_alignment/project/align_pipeline.py compare  # 對齊前後對照
```

## 這一章最重要的三句話

1. **SFT 只教模型「什麼是對的」，從來沒教它「什麼是錯的」。**
2. **獎勵模型不預測分數，它預測「A 比 B 好的機率」。**
3. **DPO 證明了：最佳策略和獎勵函數之間有解析解，所以獎勵模型可以不用存在。**

---

## 驗收

讀完這一章、跑完專案之後，做一次 [習題.md](習題.md)。
題目附提示與解答，標示 **【動手】** 的請實際跑程式驗證。

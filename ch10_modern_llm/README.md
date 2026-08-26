# 第 10 章　現代大型語言模型：LLaMA 與 Qwen 的技術解析

對應書中 10.1 ~ 10.7。

## 這一章在講什麼

你在第 7 章蓋出的 Transformer，跟現在的 LLaMA 已經不太一樣了。
七年之間有五個零件被換掉。這一章把每一個都從零手刻一次。

| 原本（2017） | 現在（2024） | 為什麼換 |
|---|---|---|
| LayerNorm | **RMSNorm** | 砍掉一半計算，效果一樣 |
| ReLU/GELU FFN | **SwiGLU** | 加一條閘門路徑，效果更好 |
| 學習式位置編碼 | **RoPE** | 只認相對位置，能外推 |
| MHA | **GQA** | KV Cache 記憶體砍到 1/8 |
| Post-LN | **Pre-LN** | 好訓練太多 |
| 密集 FFN | **MoE**（部分模型） | 參數變大但計算量不變 |

## 內容

```
ch10_modern_llm/
├── notebooks/ch10_教學.ipynb
├── src/
│   ├── rmsnorm.py        # 10.2.1 手刻 + 跟 LayerNorm 對比 + 速度實測
│   ├── swiglu.py         # 10.2.2 三個矩陣的 FFN
│   ├── rope.py           # 10.2.3 完整 RoPE，含長度外推（NTK / YaRN）
│   ├── gqa.py            # 10.3 MHA / MQA / GQA 三者比較
│   ├── moe.py            # 10.5 稀疏專家，含負載平衡
│   ├── long_context.py   # 10.6 長上下文怎麼做到的
│   └── mini_llama.py     # 把全部組起來的 Mini-LLaMA
└── project/
    └── build_mini_llama.py   # 章末專案：訓練 Mini-LLaMA + 逐項消融
```

## 執行

```bash
python -m ch10_modern_llm.src.rmsnorm       # RMSNorm 快多少
python -m ch10_modern_llm.src.rope          # RoPE 與長度外推
python -m ch10_modern_llm.src.gqa           # KV Cache 省多少
python ch10_modern_llm/project/build_mini_llama.py train
python ch10_modern_llm/project/build_mini_llama.py ablation
python ch10_modern_llm/project/build_mini_llama.py inspect --model Qwen/Qwen2-0.5B
```

---

## 驗收

讀完這一章、跑完專案之後，做一次 [習題.md](習題.md)。
題目附提示與解答，標示 **【動手】** 的請實際跑程式驗證。

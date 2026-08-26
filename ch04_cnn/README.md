# 第 4 章　卷積神經網路：讓模型學會抓住局部特徵

對應書中 4.1 ~ 4.7。

## 內容

```
ch04_cnn/
├── notebooks/ch04_教學.ipynb
├── src/
│   ├── conv_numpy.py      # 4.2 手刻卷積，跟書上的 4x4 例子完全一樣
│   ├── conv_params.py     # 4.3 四個參數、輸出尺寸公式、池化
│   ├── textcnn.py         # 4.5 TextCNN 模型定義
│   ├── data.py            # 迷你中文情感資料集 + 詞表 + DataLoader
│   └── image_cnn.py       # 4.6 LeNet 到 ResNet，含殘差塊
└── project/
    └── sentiment_textcnn.py   # 章末專案：完整可訓練 + 可預測的情感分類器
```

## 執行

```bash
python -m ch04_cnn.src.conv_numpy               # 手刻卷積，驗證書上的答案
python -m ch04_cnn.src.conv_params              # 輸出尺寸公式互動驗證
python ch04_cnn/project/sentiment_textcnn.py train
python ch04_cnn/project/sentiment_textcnn.py predict --text "這本書寫得真好"
```

## 這一章最重要的兩件事

1. **卷積核就是 n-gram 偵測器**。kernel_size=3 的 Conv1d，就是在找三字詞組。
2. **殘差連接第一次登場**。`x = x + F(x)`，之後第 5、7、12 章還會出現三次。

---

## 驗收

讀完這一章、跑完專案之後，做一次 [習題.md](習題.md)。
題目附提示與解答，標示 **【動手】** 的請實際跑程式驗證。

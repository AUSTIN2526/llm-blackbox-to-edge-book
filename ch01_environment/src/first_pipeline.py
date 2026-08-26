"""
1.3.5 ~ 1.3.6　AI 實驗室開幕

書裡那三行：
    from transformers import pipeline
    clf = pipeline("sentiment-analysis")
    print(clf("I love this book"))

這支程式把它補完，順便告訴你 pipeline 背後偷偷做了哪些事
（第 8、9 章會把這些步驟一個一個拆開）。

執行：
    python -m ch01_environment.src.first_pipeline
"""


def run_sentiment():
    from transformers import pipeline

    print("正在下載模型，第一次會慢一點，它不是當機了……\n")
    clf = pipeline("sentiment-analysis")

    samples = [
        "I love this book, it finally makes sense.",
        "The documentation put me to sleep in five minutes.",
        "It works, I guess.",
    ]
    for s in samples:
        r = clf(s)[0]
        print(f"{r['label']:<9} {r['score']:.4f}  |  {s}")


def peek_inside():
    """pipeline 到底幫你做了什麼？答案是四件事。"""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import torch

    name = "distilbert-base-uncased-finetuned-sst-2-english"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name)

    text = "I love this book, it finally makes sense."

    # 步驟 1：斷詞 → 數字（第 9 章整章在講這件事）
    enc = tok(text, return_tensors="pt")
    print("\n[1] 斷詞後的 input_ids：")
    print("   ", enc["input_ids"].tolist()[0])
    print("    還原成 token：", tok.convert_ids_to_tokens(enc["input_ids"][0]))
    print("    attention_mask：", enc["attention_mask"].tolist()[0])

    # 步驟 2：前向傳播（第 3 章講原理，第 8 章拆原始碼）
    with torch.no_grad():
        out = model(**enc)
    print("\n[2] 模型輸出的 logits：", out.logits.tolist()[0])

    # 步驟 3：Softmax 轉成機率（第 3 章）
    probs = out.logits.softmax(dim=-1)
    print("[3] Softmax 之後：", [round(p, 4) for p in probs.tolist()[0]])

    # 步驟 4：查表變成人看得懂的標籤
    idx = int(probs.argmax())
    print("[4] 對應標籤：", model.config.id2label[idx])

    print("""
所以 pipeline 只是把「斷詞 → 前向傳播 → Softmax → 查表」
這四步包成一行。它不是魔法，只是很貼心。
這四步在後面各章會被逐一拆開重寫一次。
""")


def main():
    try:
        run_sentiment()
        peek_inside()
    except ImportError:
        print("transformers 還沒裝：pip install transformers")
    except Exception as e:
        print(f"執行失敗：{e}")
        print("常見原因是網路連不到 Hugging Face，可以試試：")
        print("    export HF_ENDPOINT=https://hf-mirror.com")


if __name__ == "__main__":
    main()

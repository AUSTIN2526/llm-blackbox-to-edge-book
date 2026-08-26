"""
9.3.1　實際玩一次 Tokenizer

這一節全部是「踩雷示範」。每一個坑我都遇過。

執行：
    python -m ch09_tokenizer_embedding.src.tokenizer_play
"""
import torch


def basic_usage(name="bert-base-uncased"):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    text = "The cat sat on the mat."

    enc = tok(text)
    print(f"  原文        {text}")
    print(f"  input_ids   {enc['input_ids']}")
    print(f"  tokens      {tok.convert_ids_to_tokens(enc['input_ids'])}")
    print(f"  還原        {tok.decode(enc['input_ids'])}")
    print(f"  attention   {enc['attention_mask']}")

    print("""
  三個輸出的意思
    input_ids       每個 token 在詞彙表裡的編號
    attention_mask  1 是真的、0 是 padding，告訴模型哪些要看
    token_type_ids  區分第一句和第二句（只有 BERT 這類有）
""")
    return tok


def subword_demo(tok):
    """看 subword 怎麼切。"""
    words = ["playing", "unhappiness", "tokenization", "antidisestablishmentarianism",
             "Transformer", "LoRA", "Kubernetes"]
    print(f"  {'原字':<34}{'切出來的 token'}")
    print("  " + "─" * 74)
    for w in words:
        toks = tok.tokenize(w)
        print(f"  {w:<34}{toks}")

    print("""
  ★ 那個 ## 代表「接在前一個 token 後面，中間沒有空格」。
    還原文字時才知道哪裡該補空格。

  越少見的字，被切得越碎。這是 subword 的特性，也是它的優點——
  再罕見的字也能表示，不會變成 <unk>。
""")


def number_trap(name="gpt2"):
    """★ 為什麼 LLM 算數學會出錯。"""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    print("  數字在 GPT-2 裡怎麼被切\n")
    print(f"  {'數字':<16}{'token 數':<12}{'切成什麼'}")
    print("  " + "─" * 60)
    for n in ["1", "12", "123", "1234", "12345", "1000000", "3.14159", "2024"]:
        toks = tok.tokenize(n)
        print(f"  {n:<16}{len(toks):<12}{toks}")

    print("""
  ★ 這就是「為什麼 LLM 算數學會出錯」的答案之一。

    1234 可能被切成 ['12', '34']，模型看到的不是「一千兩百三十四」，
    而是兩個沒什麼關係的符號。要它做加法，等於要它在符號層面
    背下所有組合的結果。

    後來的模型（LLaMA-3、Qwen2）刻意把數字**逐位切開**，
    每個數字一個 token，算數能力就好很多。

  你可以自己驗證：
      AutoTokenizer.from_pretrained("meta-llama/Llama-3-8B").tokenize("1234")
""")


def chinese_cost():
    """★ 為什麼中文比英文貴。"""
    from transformers import AutoTokenizer

    pairs = [
        ("Hello, how are you today?", "你好，你今天過得如何？"),
        ("Machine learning is fascinating.", "機器學習非常迷人。"),
        ("The quick brown fox jumps over the lazy dog.",
         "敏捷的棕色狐狸跳過懶惰的狗。"),
    ]

    for model in ["gpt2", "bert-base-chinese"]:
        try:
            tok = AutoTokenizer.from_pretrained(model)
        except Exception:
            continue
        print(f"\n  【{model}】")
        print(f"  {'語言':<8}{'字數':<8}{'token 數':<12}{'每字 token'}")
        print("  " + "─" * 46)
        for en, zh in pairs:
            for label, text in [("英文", en), ("中文", zh)]:
                n = len(tok.tokenize(text))
                print(f"  {label:<8}{len(text):<8}{n:<12}{n/len(text):.2f}")
            print()

    print("""
  ★ 用英文為主的 tokenizer（例如 GPT-2）處理中文，
    常常一個字就是好幾個 token（因為它是 byte-level，一個中文字要 3 個 byte）。

    這代表三件事：
      1. 同樣長度的上下文，中文能塞的內容少很多
      2. API 按 token 計費的話，中文比英文貴
      3. 生成速度也比較慢

    這就是為什麼第 10 章講 Qwen 的時候，
    「中文 tokenizer 效率」會是一個實務上的重要考量。
""")


def whitespace_trap(name="gpt2"):
    """★ 空白的坑。做 prompt 工程時一定要知道。"""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    print(f"  {'輸入（用 | 標示邊界）':<28}{'token'}")
    print("  " + "─" * 62)
    for text in ["hello", " hello", "hello ", "Hello", " Hello", "  hello"]:
        print(f"  |{text}|{'':<{max(0, 26-len(text)-2)}}{tok.tokenize(text)}")

    print("""
  ★ "hello" 和 " hello"（前面多一個空白）是**不同的 token**。

    這在 prompt 工程時會咬你一口。例如你寫：

        prompt = "問題：" + question + "\n回答："

    結尾有沒有空白、有沒有換行，切出來的 token 完全不同，
    模型的行為也會不一樣。

    這也是為什麼 few-shot prompt 的格式要保持絕對一致。
""")


def special_tokens(tok):
    print(f"  {'特殊 token':<20}{'內容':<16}{'id'}")
    print("  " + "─" * 46)
    for attr in ["cls_token", "sep_token", "pad_token", "unk_token",
                 "mask_token", "bos_token", "eos_token"]:
        val = getattr(tok, attr, None)
        if val:
            tid = getattr(tok, attr + "_id", "?")
            print(f"  {attr:<20}{str(val):<16}{tid}")

    print("""
  ★ 一個很常見的錯誤：GPT-2 沒有 pad_token。

    你直接做 batch padding 會噴錯。標準解法是：

        tok.pad_token = tok.eos_token

    但這樣做的話，記得 attention_mask 一定要傳，
    不然模型會把 padding 當成真的 <eos> 來處理。
""")


def batch_and_offsets(tok):
    """padding、truncation、offset mapping。"""
    texts = ["Short.", "This is a much longer sentence for demonstration purposes."]

    enc = tok(texts, padding=True, truncation=True, max_length=12, return_tensors="pt")
    print("  批次編碼（padding=True, truncation=True, max_length=12）")
    print(f"    input_ids\n{enc['input_ids']}")
    print(f"    attention_mask\n{enc['attention_mask']}")

    print("""
    ★ 注意 attention_mask：短句子後面補的 0 就是 padding。
      這件事從第 4 章 padding_idx、第 5 章 pack_padded_sequence、
      第 6 章 ignore_index、第 7 章 padding mask 一路講到現在。
      精神都一樣：告訴模型哪些東西是假的。
""")

    # offset mapping：把 token 對回原文的字元位置
    fast = tok("The cat sat", return_offsets_mapping=True)
    if "offset_mapping" in fast:
        print("  offset_mapping（把 token 對回原文的字元區間）")
        toks = tok.convert_ids_to_tokens(fast["input_ids"])
        for t, off in zip(toks, fast["offset_mapping"]):
            print(f"    {t:<12}{off}")
        print("""
    ★ 這個在做 NER、抽取式問答時是必需的——
      模型輸出的是 token 位置，你要把它對回原文的字元位置才能標記出來。
      注意特殊 token 的 offset 是 (0, 0)。
""")


def main():
    try:
        print("─" * 4 + " 基本用法 " + "─" * 52)
        tok = basic_usage()
        print("─" * 4 + " subword 怎麼切 " + "─" * 46)
        subword_demo(tok)
        print("─" * 4 + " ★ 數字的坑（為什麼 LLM 算數學會錯） " + "─" * 26)
        number_trap()
        print("─" * 4 + " ★ 中文的成本 " + "─" * 48)
        chinese_cost()
        print("─" * 4 + " ★ 空白的坑 " + "─" * 50)
        whitespace_trap()
        print("─" * 4 + " 特殊 token " + "─" * 50)
        special_tokens(tok)
        print("─" * 4 + " 批次與 offset " + "─" * 48)
        batch_and_offsets(tok)
    except ImportError:
        print("需要 transformers：pip install transformers")
    except Exception as e:
        print(f"執行失敗：{e}\n可試試 export HF_ENDPOINT=https://hf-mirror.com")


if __name__ == "__main__":
    main()

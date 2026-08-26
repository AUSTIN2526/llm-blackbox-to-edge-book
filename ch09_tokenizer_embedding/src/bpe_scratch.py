"""
9.2.1　BPE，把常見的黏起來

從零實作 Byte Pair Encoding，合併過程跟書上 9.2.1 完全一樣。

執行：
    python -m ch09_tokenizer_embedding.src.bpe_scratch
"""
from collections import Counter, defaultdict


def get_stats(vocab):
    """統計所有相鄰的符號對出現幾次。"""
    pairs = defaultdict(int)
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[(symbols[i], symbols[i + 1])] += freq
    return pairs


def merge_pair(pair, vocab):
    """把指定的一對合併成一個符號。"""
    merged = "".join(pair)
    bigram = " ".join(pair)
    return {word.replace(bigram, merged): freq for word, freq in vocab.items()}


def train_bpe(corpus_freq, num_merges=10, verbose=True):
    """訓練 BPE。

    corpus_freq: {"low": 5, "lower": 2, ...}
    回傳合併規則的順序清單。
    """
    # 一開始每個字都拆成單一字元，結尾加 </w> 標記詞尾
    vocab = {" ".join(word) + " </w>": freq for word, freq in corpus_freq.items()}
    merges = []

    if verbose:
        print("  初始狀態（每個字拆成單一字元）")
        for w, f in vocab.items():
            print(f"    {w:<28}{f}")
        print()

    for i in range(num_merges):
        pairs = get_stats(vocab)
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        count = pairs[best]

        if verbose:
            top3 = sorted(pairs.items(), key=lambda x: -x[1])[:3]
            detail = "  ".join(f"({a},{b}):{n}" for (a, b), n in top3)
            print(f"  第 {i+1} 輪  最高頻的對：{detail}")
            print(f"           合併 ({best[0]}, {best[1]}) -> {''.join(best)}   出現 {count} 次")

        vocab = merge_pair(best, vocab)
        merges.append(best)

        if verbose:
            for w, f in vocab.items():
                print(f"             {w:<28}{f}")
            print()

    return merges, vocab


def apply_bpe(word, merges):
    """用學到的規則去切一個新字。順序很重要，要照訓練時的順序套用。"""
    symbols = list(word) + ["</w>"]
    for pair in merges:
        i = 0
        while i < len(symbols) - 1:
            if (symbols[i], symbols[i + 1]) == pair:
                symbols[i:i + 2] = ["".join(pair)]
            else:
                i += 1
    return symbols


def book_example():
    """書上 9.2.1 的例子。"""
    print("""
  BPE 的想法非常簡單：
    1. 一開始每個字都拆成單一字元
    2. 找出出現最多次的相鄰對，把它們黏起來變成新符號
    3. 重複，直到達到目標詞彙表大小

  「把常見的黏起來」，就這樣。
""")
    corpus = {"low": 5, "lowest": 2, "newer": 6, "wider": 3, "new": 2}
    print(f"  語料（字：出現次數）{corpus}\n")
    merges, final = train_bpe(corpus, num_merges=6)

    print("  學到的合併規則（順序很重要）")
    for i, (a, b) in enumerate(merges, 1):
        print(f"    {i}. ({a}, {b}) -> {a}{b}")

    print("\n  用學到的規則去切沒看過的字")
    for word in ["newest", "lower", "widest", "slow"]:
        print(f"    {word:<12} -> {apply_bpe(word, merges)}")

    print("""
  ★ 注意 "newest" 這種訓練時沒出現過的字，
    BPE 還是能把它切成有意義的片段。這就是 subword 的威力：

      詞彙表不用很大，但幾乎不會遇到 <unk>。

  這解決了 9.1.1 說的兩難：
    整詞切  -> 詞彙表爆炸，而且一定會遇到沒看過的字
    字元切  -> 序列變超長，而且單一字元沒什麼語意
    subword -> 兩者的折衷，也是現在所有 LLM 的標準做法
""")


def why_hard():
    print("""
  9.1.1　為什麼切字這麼難

  英文
    看起來很簡單，用空白切就好？
      "don't"      -> don / ' / t ? 還是 do / n't ?
      "New York"   -> 兩個詞還是一個詞？
      "state-of-the-art" -> 切幾份？

  中文、日文
    ★ 根本沒有空白。
      「南京市長江大橋」
        -> 南京市 / 長江大橋   （南京市的長江大橋）
        -> 南京 / 市長 / 江大橋 （南京的市長叫江大橋）
      同一串字，兩種切法，意思完全不同。

  9.1.2　三種切法

  ┌──────────┬────────────────┬──────────────────┬──────────────────┐
  │          │ 詞彙表大小     │ 序列長度         │ 沒看過的字       │
  ├──────────┼────────────────┼──────────────────┼──────────────────┤
  │ 整詞切   │ 幾十萬，爆炸   │ 短               │ ★ 一定會有 <unk> │
  │ 字元切   │ 幾千，很小     │ ★ 超長           │ 幾乎不會有       │
  │ subword  │ 三萬到十五萬   │ 適中             │ 幾乎不會有       │
  └──────────┴────────────────┴──────────────────┴──────────────────┘

  現在所有 LLM 都用 subword。
""")


def demo_chinese():
    """中文的 BPE 會學到什麼？"""
    corpus = {
        "機器學習": 10, "深度學習": 8, "機器翻譯": 5,
        "學習率": 6, "深度神經網路": 4, "機器人": 3,
    }
    print(f"  中文語料 {corpus}\n")
    merges, _ = train_bpe(corpus, num_merges=5, verbose=False)

    print("  學到的合併規則")
    for i, (a, b) in enumerate(merges, 1):
        print(f"    {i}. ({a}, {b}) -> {a}{b}")

    print("""
  BPE 自己從資料裡學出了「機器」「學習」「深度」這些詞，
  沒有人給它字典，也沒有人告訴它中文的斷詞規則。

  ★ 這就是為什麼 SentencePiece（9.2.4）可以「語言無關」——
    它把所有東西都當成 unicode 字元序列，連空白也當成一般字元處理，
    然後讓演算法自己找出常見的組合。
""")


def main():
    why_hard()
    print("─" * 4 + " 9.2.1 BPE 訓練過程 " + "─" * 42)
    book_example()
    print("─" * 4 + " 中文的 BPE " + "─" * 50)
    demo_chinese()


if __name__ == "__main__":
    main()

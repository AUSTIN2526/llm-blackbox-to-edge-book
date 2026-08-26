"""
9.2.2 ~ 9.2.4　WordPiece、Unigram、SentencePiece

執行：
    python -m ch09_tokenizer_embedding.src.wordpiece
"""
from collections import defaultdict


def wordpiece_score(pair_freq, freq_a, freq_b):
    """WordPiece 的評分標準。

        score = freq(AB) / (freq(A) × freq(B))

    ★ 跟 BPE 的差別：
      BPE 挑「出現最多次的一對」
      WordPiece 挑「最黏的一對」——也就是「這兩個很常一起出現，
                   而且分開時各自沒那麼常見」的組合。

    這樣可以避免把 "the" 這種超高頻但沒什麼資訊的東西黏到別人身上。
    """
    return pair_freq / (freq_a * freq_b)


def compare_bpe_wordpiece():
    """用同一組資料，看兩種標準會選出不同的答案。"""
    # 假設的統計資料
    symbol_freq = {"e": 100, "s": 80, "t": 90, "th": 60, "in": 40, "g": 30}
    pair_freq = {
        ("e", "s"): 50,      # 都很高頻，一起出現也多
        ("in", "g"): 38,     # "ing"，非常黏
        ("t", "h"): 55,
    }

    print(f"  {'候選對':<14}{'一起出現':<12}{'BPE 分數':<14}{'WordPiece 分數':<18}")
    print("  " + "─" * 60)

    bpe_best = max(pair_freq, key=pair_freq.get)
    wp_scores = {}
    for (a, b), n in pair_freq.items():
        fa = symbol_freq.get(a, 50)
        fb = symbol_freq.get(b, 50)
        wp = wordpiece_score(n, fa, fb)
        wp_scores[(a, b)] = wp
        print(f"  {a}+{b:<12}{n:<12}{n:<14}{wp:<18.6f}")

    wp_best = max(wp_scores, key=wp_scores.get)
    print(f"\n  BPE 會選        ({bpe_best[0]}, {bpe_best[1]})   —— 因為出現最多次")
    print(f"  WordPiece 會選  ({wp_best[0]}, {wp_best[1]})   —— 因為最黏")

    print("""
  ★ WordPiece 選了 "ing"，因為 "in" 和 "g" 分開時沒那麼常見，
    但一起出現的比例特別高，代表它們是一個有意義的單位。

    BPE 選了高頻但比較沒資訊量的組合。

  這就是為什麼 BERT 用 WordPiece，切出來的 subword 常常對應到
  真實的詞素（詞根、字首、字尾）。
""")


def explain_hashhash():
    """那兩個井字號是什麼意思。"""
    print("""
  9.2.2　那個 ## 是什麼

  BERT 的 tokenizer 切出來會長這樣：

      "playing"  ->  ['play', '##ing']
      "unhappy"  ->  ['un', '##ha', '##pp', '##y']

  ## 代表「我是接在前一個 token 後面的，中間沒有空格」。

  ★ 為什麼需要這個標記？因為還原的時候要知道哪裡該補空格。

      ['play', '##ing']  -> "playing"     （不補空格）
      ['play', 'ing']    -> "play ing"    （補空格）

  沒有這個標記，你就沒辦法從 token 還原回原文。

  GPT 系列用的是不同的做法（Byte-level BPE），
  它把空白編碼成一個特殊字元 Ġ（在某些顯示裡看起來像 Ġ 或 ▁）：

      " playing" -> ['Ġplay', 'ing']

  ★ 這就是為什麼 " hello" 和 "hello" 在 GPT 裡是不同的 token。
    這件事會在 prompt 工程時咬你一口——多一個空白，token 就變了。
""")


def explain_unigram_and_sp():
    print("""
  9.2.3　Unigram，從大詞彙表往下刪

  BPE 和 WordPiece 是「由下往上」：從單一字元開始，一直合併。
  Unigram 反過來，「由上往下」：

    1. 先建一個超大的候選詞彙表（所有可能的 subword）
    2. 用機率模型算「拿掉某個詞，整體的 loss 會變多少」
    3. 把影響最小的那批刪掉
    4. 重複，直到達到目標大小

  ★ 好處是它可以給出「多種切法及其機率」，
    這在做資料增強（subword regularization）時很有用。

  ALBERT、T5、XLNet 用的是這個。

  9.2.4　SentencePiece，不是演算法，是工具

  這是最多人搞混的一點。

    ★ SentencePiece 不是一種斷詞演算法，它是一個「工具箱」。
      裡面可以選 BPE 或 Unigram 當演算法。

  它真正的貢獻是三件事：

    1. 語言無關
       把輸入當成純 unicode 字元序列，不預設任何語言的斷詞規則。
       所以中文、日文、泰文都能用同一套流程。

    2. 空白也是一個字元
       用 ▁（U+2581）表示空白。這樣切分和還原完全可逆，
       不需要 ## 這種特殊標記。

         "Hello world" -> ['▁Hello', '▁world']

    3. 可以直接從原始文字訓練
       不需要先做 pre-tokenization（先用空白切），
       這對沒有空白的語言特別重要。

  LLaMA、Qwen、T5、mBART 都用 SentencePiece。

  一句話總結
  ──────────
    BPE / WordPiece / Unigram  是演算法
    SentencePiece / tokenizers 是實作這些演算法的工具
""")


def which_model_uses_what():
    print(f"  {'模型':<20}{'演算法':<20}{'工具':<18}{'詞彙表大小'}")
    print("  " + "─" * 74)
    rows = [
        ("BERT", "WordPiece", "HF tokenizers", "30,522"),
        ("RoBERTa", "Byte-level BPE", "HF tokenizers", "50,265"),
        ("GPT-2", "Byte-level BPE", "HF tokenizers", "50,257"),
        ("GPT-4", "Byte-level BPE", "tiktoken", "~100,000"),
        ("T5 / ALBERT", "Unigram", "SentencePiece", "32,000"),
        ("LLaMA-2", "BPE", "SentencePiece", "32,000"),
        ("LLaMA-3", "Byte-level BPE", "tiktoken 風格", "128,256"),
        ("Qwen2", "Byte-level BPE", "HF tokenizers", "151,936"),
    ]
    for r in rows:
        print(f"  {r[0]:<20}{r[1]:<20}{r[2]:<18}{r[3]}")

    print("""
  ★ 注意詞彙表大小的趨勢：越來越大。

    LLaMA-2 是 32K，LLaMA-3 直接跳到 128K，Qwen2 是 152K。

    為什麼？因為詞彙表大 -> 同樣的文字切出來的 token 少 ->
    上下文能塞更多內容、生成更快、多語言支援更好。

    代價是 Embedding 層和輸出層變大。但在幾十億參數的模型裡，
    這點代價很划算。第 10 章講 Qwen 的時候會再提到這件事。
""")


def main():
    print("─" * 4 + " 9.2.2 WordPiece vs BPE " + "─" * 38)
    compare_bpe_wordpiece()
    explain_hashhash()
    print("─" * 4 + " 9.2.3~9.2.4 Unigram 與 SentencePiece " + "─" * 24)
    explain_unigram_and_sp()
    print("─" * 4 + " 誰用什麼 " + "─" * 52)
    which_model_uses_what()


if __name__ == "__main__":
    main()

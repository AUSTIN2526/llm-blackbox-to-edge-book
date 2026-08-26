"""
10.6　長上下文是怎麼做到的

執行：
    python -m ch10_modern_llm.src.long_context
"""


def the_problem():
    print("""
  問題有兩層
  ──────────

  第一層：計算和記憶體
    Attention 是 O(n²)。序列長度變 10 倍，注意力矩陣變 100 倍。
    KV Cache 是 O(n)，但係數很大。

  第二層：模型根本沒學過那麼長
    位置編碼在訓練長度之外沒有意義（第 7.4.3、10.2.3 講過）。
    就算你記憶體夠，模型也不知道「第 100000 個位置」是什麼概念。

  ★ 這兩個問題要分開解。很多人只解了第一層，然後抱怨效果很差。
""")

    print(f"  {'序列長度':<14}{'注意力矩陣元素數':<24}{'fp16 記憶體（單頭）'}")
    print("  " + "─" * 60)
    for n in [512, 2048, 8192, 32768, 131072]:
        elems = n * n
        mem = elems * 2 / 1e9
        print(f"  {n:<14}{elems:<24,}{mem:>10.2f} GB")

    print("""
  ★ 128K 的上下文，光是一個頭的注意力矩陣就要 34 GB。
    乘上 32 個頭、80 層，這數字完全不可能。

    所以長上下文的第一件事，是根本不要把那張矩陣算出來。
""")


def solutions():
    print("""
  五類解法
  ────────

  1. FlashAttention —— 不把矩陣存下來
     ★ 這是最重要的一個，而且它是「無損」的。

     想法：分塊計算 + online softmax。
     把 Q、K、V 切成小塊，一塊一塊算，算完就丟，
     用數學技巧保證最後結果跟一次算完完全一樣。

     記憶體從 O(n²) 降到 O(n)，速度還變快（因為減少了記憶體搬運）。

     ★ 你在 PyTorch 裡直接用 F.scaled_dot_product_attention()
       就會自動走 FlashAttention（如果硬體支援）。

  2. RoPE scaling —— 讓位置編碼能外推
     Position Interpolation、NTK-aware、YaRN（10.2.3 講過）。
     這解的是「第二層」問題。

  3. 稀疏注意力 —— 不是每個位置都要看全部
     Sliding Window（Mistral）：只看前 W 個位置
     StreamingLLM：保留最前面幾個 token（attention sink）+ 最近的視窗
     Longformer：局部視窗 + 少數全域 token

     ★ 這類方法是「有損」的，會犧牲一些長距離的資訊。

  4. GQA / MQA —— 減少 KV Cache（10.3 講過）

  5. 架構外的做法 —— RAG
     ★ 與其把整本書塞進上下文，不如檢索出相關的幾段。
       通常更便宜、更準確。第 9 章章末專案做的就是這個。

  ★ 一個很重要的實務觀察

    「支援 128K」不等於「128K 都好用」。
    很多模型有「lost in the middle」現象：
    放在開頭和結尾的資訊記得住，放中間的常常被忽略。

    測試長上下文模型時，記得做 needle-in-a-haystack 測試——
    把一句話藏在文件的不同位置，看模型找不找得到。
""")


def sliding_window_demo():
    """滑動視窗注意力的 mask 長什麼樣。"""
    import torch

    def sliding_window_mask(n, window):
        i = torch.arange(n).unsqueeze(1)
        j = torch.arange(n).unsqueeze(0)
        return (j <= i) & (j > i - window)

    n, w = 10, 4
    m = sliding_window_mask(n, w)

    print(f"  Sliding Window Mask（序列長 {n}，視窗 {w}）\n")
    print("       " + "".join(f"{j:>4}" for j in range(n)))
    for i in range(n):
        row = "".join("  ■ " if m[i, j] else "  · " for j in range(n))
        print(f"  {i:<4}{row}")
    print("\n     ■ = 可以看　· = 遮住")

    print(f"""
  ★ 跟第 7 章的 causal mask 比較：
    causal mask 是完整的下三角（每個位置看得到前面全部）
    sliding window 只看前 {w} 個

    計算量從 O(n²) 變成 O(n·w)，跟序列長度變成線性關係。

  ★ 但這樣不就看不到遠處了嗎？
    Mistral 的觀察是：堆很多層之後，資訊會「傳遞」出去。
    第 1 層只看得到 4 格，第 2 層看得到第 1 層的 4 格（等於 8 格）⋯
    32 層之後，理論感受野是 32 × 4 = 128 格。

    這跟第 4 章 CNN 堆很多層擴大感受野是同一個道理。
""")


def practical_checklist():
    print("""
  實務檢查清單
  ────────────

  當你要用長上下文模型時，先確認這幾件事：

  1. 模型 config 裡的 rope_scaling 是什麼？
       {"type": "dynamic", "factor": 4.0}
     沒有這個欄位，代表它可能只是「能塞進去」但效果不保證。

  2. 有沒有開 FlashAttention？
       model = AutoModelForCausalLM.from_pretrained(
           name, attn_implementation="flash_attention_2")
     沒開的話記憶體會爆得很快。

  3. KV Cache 記憶體算過了嗎？
       2 × 層數 × kv_頭數 × 頭維度 × 序列長度 × batch × 2 bytes

  4. 做過 needle-in-a-haystack 測試了嗎？
     不要相信規格書上的數字，自己測。

  5. 真的需要長上下文嗎？
     ★ 很多時候 RAG 更便宜也更準。
       128K 的 prompt 每次都要重新算，成本很高。
       檢索出 3 段相關內容通常就夠了。
""")


def main():
    print("─" * 4 + " 問題有兩層 " + "─" * 48)
    the_problem()
    print("─" * 4 + " 五類解法 " + "─" * 50)
    solutions()
    print("─" * 4 + " 滑動視窗長什麼樣 " + "─" * 42)
    sliding_window_demo()
    print("─" * 4 + " 實務檢查清單 " + "─" * 46)
    practical_checklist()


if __name__ == "__main__":
    main()

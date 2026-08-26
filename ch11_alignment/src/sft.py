"""
11.2.1　SFT，學會怎麼應對，以及它為什麼不夠

執行：
    python -m ch11_alignment.src.sft
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


CHAT_TEMPLATE = """<|user|>
{instruction}
<|assistant|>
{output}<|end|>"""


def build_sft_example(tokenizer_like, instruction, output, mask_prompt=True):
    """把一筆 SFT 資料變成 input_ids 和 labels。

    ★ 這個函式裡藏著 SFT 最重要、也最常被做錯的一件事：loss mask。

    問題：SFT 的訓練目標還是「預測下一個 token」，
          但如果連問題的部分也算 loss，模型會花力氣去學「怎麼生成問題」。

    我們要的是「看到問題，生成好的回答」，不是「生成問題」。

    解法：把 prompt 那段的 label 設成 -100。
          CrossEntropyLoss 的 ignore_index 預設就是 -100，會自動跳過。
    """
    prompt = CHAT_TEMPLATE.split("{output}")[0].format(instruction=instruction)
    full = CHAT_TEMPLATE.format(instruction=instruction, output=output)

    prompt_ids = tokenizer_like(prompt)
    full_ids = tokenizer_like(full)

    labels = list(full_ids)
    if mask_prompt:
        for i in range(len(prompt_ids)):
            labels[i] = -100          # ★ 這一行就是全部的關鍵

    return full_ids, labels


def demo_loss_mask():
    """用簡化的 tokenizer 示範 loss mask 的效果。"""
    # 一個假的字元級 tokenizer
    vocab = {c: i for i, c in enumerate(sorted(set(
        "abcdefghijklmnopqrstuvwxyz <>|/\n解釋什麼是過擬合模型把訓練資料的雜訊也記下來了"
    )))}
    def tok(s):
        return [vocab.get(c, 0) for c in s]

    ids, labels = build_sft_example(tok, "解釋什麼是過擬合",
                                    "過擬合是模型把訓練資料的雜訊也記下來了")

    n_masked = sum(1 for x in labels if x == -100)
    print(f"  總長度 {len(ids)}，被 mask 掉的 {n_masked} 個（prompt 部分）")
    print(f"  實際算 loss 的只有 {len(ids) - n_masked} 個 token（回答部分）\n")
    print(f"  labels 前 30 個（-100 代表不算 loss）")
    print(f"    {labels[:30]}")

    print("""
  ★ 不做 loss mask 會怎樣？

    模型會同時學「怎麼問問題」和「怎麼回答」。
    結果是它可能在你問完之後，自己又生成一個新問題然後自問自答。

    這是 SFT 最常見的 bug，而且很隱蔽——loss 看起來正常，
    只有實際生成的時候才會發現不對。

  ★ 另一個相關的坑：template 不一致

    訓練時用 <|user|>...<|assistant|>，
    推論時卻直接餵原始問題，模型會表現得很差。

    正確做法是用 tokenizer.apply_chat_template()，
    讓訓練和推論用同一套格式。
""")


def sft_loss_example():
    """SFT 的 loss 就是普通的 CrossEntropy，只是有 ignore_index。"""
    torch.manual_seed(0)
    vocab, seq = 100, 8

    logits = torch.randn(1, seq, vocab)
    labels = torch.randint(0, vocab, (1, seq))
    labels[0, :4] = -100                     # 前四個是 prompt，不算

    loss_all = F.cross_entropy(logits.view(-1, vocab),
                               torch.randint(0, vocab, (seq,)))
    loss_masked = F.cross_entropy(logits.view(-1, vocab), labels.view(-1),
                                  ignore_index=-100)

    print(f"  全部算 loss           {loss_all.item():.4f}   （8 個 token）")
    print(f"  只算回答部分的 loss   {loss_masked.item():.4f}   （4 個 token）")
    print("""
  程式上就這麼簡單：

      loss = F.cross_entropy(logits, labels, ignore_index=-100)

  難的不是程式，是記得要做這件事。
""")


def why_sft_is_not_enough():
    """★ 11.2.1 的核心：SFT 的三個極限。"""
    print("""
  SFT 為什麼不夠

  1. ★ 它只能模仿，不知道好壞

     SFT 的訓練目標是「把標準答案的機率拉高」，
     但它從來沒有被告知什麼是不好的回答。

     模型看到的世界裡只有正確答案，沒有負面教材。
     這就像只給學生看滿分考卷，卻從來不告訴他哪裡會被扣分。

  2. ★ 好答案不只一個

     「幫我寫一首詩」有無限多種好答案。
     SFT 逼模型去擬合某一個特定的答案，這在數學上是有問題的——
     它會讓模型的輸出趨向所有答案的平均，結果變得平庸而安全。

     這也解釋了為什麼純 SFT 的模型講話常常很無聊。

  3. ★ 寫答案比排序難太多

     要人類寫一篇完美的回答，很貴而且很慢。
     但要人類看兩個回答然後說「B 比較好」，快非常多，
     而且不同標註者之間的一致性更高。

     ★ 這一點是整個 RLHF 存在的根本理由。

  下一節的獎勵模型，就是為了把「B 比較好」這種比較訊號，
  變成模型可以優化的數字。
""")


def demo_averaging_problem():
    """用一個小實驗說明「趨向平均」的問題。"""
    torch.manual_seed(0)
    print("""
  「趨向平均」是什麼意思？用一個具體例子。

  假設同一個問題有三個都很好的答案，分別對應到向量空間的三個點。
  SFT 用 CrossEntropy 去擬合它們，最後會學到什麼？
""")
    # 三個「好答案」在 2D 空間的位置
    good_answers = torch.tensor([[2.0, 0.0], [-1.0, 1.7], [-1.0, -1.7]])
    print(f"  三個好答案的位置：")
    for i, a in enumerate(good_answers.tolist(), 1):
        print(f"    答案 {i}  {[round(x, 2) for x in a]}")

    # 最小化到所有點的平方距離 -> 就是平均
    param = torch.zeros(2, requires_grad=True)
    opt = torch.optim.SGD([param], lr=0.1)
    for _ in range(200):
        opt.zero_grad()
        loss = ((param - good_answers) ** 2).sum(-1).mean()
        loss.backward()
        opt.step()

    print(f"\n  模型學到的：{[round(x, 4) for x in param.detach().tolist()]}")
    print(f"  三個答案的平均：{[round(x, 4) for x in good_answers.mean(0).tolist()]}")
    print("""
  ★ 模型學到的是「三個答案的平均」，而那個平均點
    可能根本不是一個好答案（它在三個好答案的正中間，哪個都不像）。

    這就是為什麼純 SFT 的模型容易講出「安全但無聊」的話。

    RLHF 的做法不同：它不要求模型去擬合某個特定答案，
    只要求「往人類比較喜歡的方向移動」。
    這樣模型可以停在三個好答案的任何一個上，而不是被拉到中間。
""")


def main():
    print("─" * 4 + " ★ loss mask：SFT 最常被做錯的事 " + "─" * 28)
    demo_loss_mask()
    print("─" * 4 + " SFT 的 loss 長什麼樣 " + "─" * 42)
    sft_loss_example()
    print("─" * 4 + " ★ SFT 為什麼不夠 " + "─" * 46)
    why_sft_is_not_enough()
    print("─" * 4 + " 「趨向平均」的實驗 " + "─" * 44)
    demo_averaging_problem()


if __name__ == "__main__":
    main()

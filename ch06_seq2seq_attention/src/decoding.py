"""
6.2　解碼策略，同一個模型不同的講話方式

模型每一步吐出來的是一整排 logits，
「要挑哪一個」是完全獨立的另一件事——這就是解碼策略。

★ 這一節的內容，就是你之後在 model.generate() 裡調的那些參數：
    do_sample, temperature, top_k, top_p, num_beams, repetition_penalty

執行：
    python -m ch06_seq2seq_attention.src.decoding
"""
import torch
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────
# 6.2.1　Greedy
# ─────────────────────────────────────────────────────────
def greedy(logits):
    """每次都挑機率最高的。快、穩定，但容易講出很無聊、很重複的話。"""
    return logits.argmax(-1)


# ─────────────────────────────────────────────────────────
# 6.2.3　Sampling 家族
# ─────────────────────────────────────────────────────────
def apply_temperature(logits, temperature=1.0):
    """temperature 在調整機率分布的「陡峭程度」。

        T < 1  分布變陡 -> 更保守、更接近 greedy
        T = 1  原本的分布
        T > 1  分布變平 -> 更隨機、更有創意（也更容易胡說）

    T -> 0 的極限就是 greedy。
    """
    if temperature <= 0:
        raise ValueError("temperature 要大於 0")
    return logits / temperature


def top_k_filter(logits, k=50):
    """只留機率最高的 k 個，其餘設成 -inf。

    問題：k 是固定的。分布很陡的時候（答案很明確），
          k=50 會把一堆垃圾選項也放進來。
    """
    if k <= 0:
        return logits
    k = min(k, logits.size(-1))
    kth = logits.topk(k, dim=-1).values[..., -1, None]
    return logits.masked_fill(logits < kth, float("-inf"))


def top_p_filter(logits, p=0.9):
    """核採樣（nucleus sampling）：從機率最高的開始累加，
    加到超過 p 就停，只留這些。

    好處是候選數量會隨著分布自動調整：
      分布很陡（答案明確）-> 可能只留 2、3 個
      分布很平（很多可能）-> 可能留 100 個

    這是現在最常用的做法，也是 model.generate(top_p=0.9) 在做的事。
    """
    sorted_logits, sorted_idx = logits.sort(descending=True, dim=-1)
    probs = sorted_logits.softmax(-1)
    cumulative = probs.cumsum(-1)

    # 累積機率超過 p 的都砍掉，但第一個一定要留（不然全砍光）
    remove = cumulative - probs > p
    remove[..., 0] = False

    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    return sorted_logits.gather(-1, sorted_idx.argsort(-1))


def repetition_penalty_filter(logits, generated, penalty=1.2):
    """對已經出現過的 token 打折，減少鬼打牆。

    這就是「LLM 為什麼一直重複同一句話」的標準解法之一。
    penalty > 1 是懲罰，= 1 是不做事。
    """
    if penalty == 1.0 or not generated:
        return logits
    logits = logits.clone()
    for tok in set(generated):
        # 注意正負要分開處理，直接除會讓負分變得更容易被選到
        if logits[tok] > 0:
            logits[tok] /= penalty
        else:
            logits[tok] *= penalty
    return logits


def sample(logits, temperature=1.0, top_k=0, top_p=1.0, generated=None, penalty=1.0):
    """把上面全部串起來。順序很重要：懲罰 -> 溫度 -> top_k -> top_p -> 抽樣。"""
    logits = repetition_penalty_filter(logits, generated or [], penalty)
    logits = apply_temperature(logits, temperature)
    if top_k:
        logits = top_k_filter(logits, top_k)
    if top_p < 1.0:
        logits = top_p_filter(logits, top_p)
    return torch.multinomial(logits.softmax(-1), num_samples=1).squeeze(-1)


# ─────────────────────────────────────────────────────────
# 6.2.2　Beam Search
# ─────────────────────────────────────────────────────────
@torch.no_grad()
def beam_search(model, src, beam_size=3, max_len=12, sos=1, eos=2,
                length_penalty=1.0):
    """同時留幾條路。

    Greedy 的問題：這一步最好，不代表整句最好。
    Beam Search 每一步保留 beam_size 條最有希望的路徑，最後挑總分最高的。

    length_penalty：不加的話，因為機率連乘（log 相加都是負的），
                    短句子天生分數高，模型會傾向講很短。
                    除以 length^penalty 可以修正這個偏誤。
    """
    device = src.device
    has_attn = hasattr(model.decoder, "attention")

    if has_attn:
        enc_outputs, hidden = model.encoder(src)
        mask = (src != model.pad_idx).long()
    else:
        _, hidden = model.encoder(src)
        enc_outputs = mask = None

    # 每條 beam：(累積 log 機率, token 序列, hidden)
    beams = [(0.0, [sos], hidden)]
    finished = []

    for _ in range(max_len):
        candidates = []
        for score, tokens, h in beams:
            if tokens[-1] == eos:
                finished.append((score, tokens))
                continue

            tok = torch.tensor([[tokens[-1]]], device=device)
            if has_attn:
                logits, new_h, _ = model.decoder.forward_step(tok, h, enc_outputs, mask)
            else:
                logits, new_h = model.decoder.forward_step(tok, h)

            log_probs = logits.log_softmax(-1)[0]
            top = log_probs.topk(beam_size)
            for lp, idx in zip(top.values.tolist(), top.indices.tolist()):
                candidates.append((score + lp, tokens + [idx], new_h))

        if not candidates:
            break
        # 只留分數最高的 beam_size 條
        beams = sorted(candidates, key=lambda x: -x[0])[:beam_size]

    finished.extend((s, t) for s, t, _ in beams)
    # 長度懲罰
    best = max(finished, key=lambda x: x[0] / (len(x[1]) ** length_penalty))
    return best[1][1:]      # 去掉 <sos>


# ─────────────────────────────────────────────────────────
# 示範
# ─────────────────────────────────────────────────────────
def demo():
    torch.manual_seed(0)
    vocab = ["貓", "狗", "鳥", "魚", "馬", "牛", "羊", "豬"]
    logits = torch.tensor([4.0, 3.5, 2.0, 1.5, 0.5, 0.2, -1.0, -2.0])

    print("  假設模型這一步吐出這些分數：")
    for w, l in zip(vocab, logits.tolist()):
        print(f"    {w}  logit={l:>6.2f}  prob={logits.softmax(-1)[vocab.index(w)]:.4f}")

    print("\n  ── temperature 的效果 " + "─" * 34)
    print(f"  {'T':<8}{'機率分布':<48}{'說明'}")
    for T in [0.3, 0.7, 1.0, 1.5, 2.0]:
        p = apply_temperature(logits, T).softmax(-1)
        note = ("很保守，幾乎等於 greedy" if T < 0.5 else
                "平衡" if T <= 1.0 else "很隨機，容易胡說")
        print(f"  {T:<8}{str([round(x, 3) for x in p.tolist()[:5]]):<48}{note}")

    print("\n  ── top_k 的效果 " + "─" * 40)
    for k in [1, 3, 5]:
        p = top_k_filter(logits.clone(), k).softmax(-1)
        alive = (p > 0).sum().item()
        print(f"  k={k:<6} 存活 {alive} 個候選   {[round(x, 3) for x in p.tolist()[:5]]}")

    print("\n  ── top_p 的效果 " + "─" * 40)
    for p_val in [0.5, 0.8, 0.95]:
        p = top_p_filter(logits.clone(), p_val).softmax(-1)
        alive = (p > 1e-8).sum().item()
        print(f"  p={p_val:<6} 存活 {alive} 個候選   {[round(x, 3) for x in p.tolist()[:5]]}")

    print("\n  ── repetition_penalty 的效果 " + "─" * 28)
    generated = [0, 0, 1]      # 「貓」出現兩次、「狗」一次
    for pen in [1.0, 1.2, 2.0]:
        p = repetition_penalty_filter(logits.clone(), generated, pen).softmax(-1)
        print(f"  penalty={pen:<6} 貓的機率 {p[0]:.4f}  狗 {p[1]:.4f}  鳥 {p[2]:.4f}")

    print("""
  ── 什麼時候用哪個 ────────────────────────────────
    翻譯、摘要、程式碼      -> greedy 或 beam search（要準確、可重現）
    聊天、寫作、創意        -> sampling + top_p=0.9, temperature=0.7~1.0
    一直重複同一句話        -> 加 repetition_penalty=1.1~1.3

  這些就是你之後在 HF 寫的：

      model.generate(
          input_ids,
          do_sample=True,           # 不寫就是 greedy
          temperature=0.7,
          top_p=0.9,
          repetition_penalty=1.1,
          max_new_tokens=100,
      )

  第 8 章 8.4.5 會打開 generate() 的原始碼，你會看到這些參數
  就是在那個迴圈裡一個一個被套用的。
""")


if __name__ == "__main__":
    demo()

"""
8.4.5　generate() 到底做了什麼

把第 6 章的解碼策略、第 8 章的 KV Cache 全部組起來，
自己寫一次 generate()，然後跟 HF 的比對。

★ 看懂這個迴圈之後，你調 temperature、top_p、repetition_penalty 這些參數時，
  心裡就有畫面了，不會再是「調調看哪個比較好」。

執行：
    python -m ch08_bert_gpt.src.generate_scratch
"""
import torch


@torch.no_grad()
def my_generate(model, input_ids, max_new_tokens=30, do_sample=False,
                temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0,
                eos_token_id=None, use_cache=True, verbose=False):
    """自己寫的 generate()。整個 HF generate 的核心就是這個迴圈。"""
    model.eval()
    tokens = input_ids
    past = None

    for step in range(max_new_tokens):
        # ★ 有 cache 的時候只餵最後一個 token 進去，因為前面的都算過了
        model_input = tokens[:, -1:] if (past is not None) else tokens

        out = model(model_input, past_key_values=past, use_cache=use_cache)
        logits = out.logits[:, -1, :]              # 只要最後一個位置的預測
        past = out.past_key_values if use_cache else None

        # ── 以下全部是第 6.2 節的內容 ──

        # 1. repetition_penalty
        if repetition_penalty != 1.0:
            for tok in set(tokens[0].tolist()):
                if logits[0, tok] > 0:
                    logits[0, tok] /= repetition_penalty
                else:
                    logits[0, tok] *= repetition_penalty

        # 2. temperature
        if do_sample and temperature != 1.0:
            logits = logits / temperature

        # 3. top_k
        if do_sample and top_k > 0:
            kth = logits.topk(min(top_k, logits.size(-1)), dim=-1).values[..., -1, None]
            logits = logits.masked_fill(logits < kth, float("-inf"))

        # 4. top_p
        if do_sample and top_p < 1.0:
            sorted_logits, sorted_idx = logits.sort(descending=True, dim=-1)
            probs = sorted_logits.softmax(-1)
            cumulative = probs.cumsum(-1)
            remove = cumulative - probs > top_p
            remove[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = sorted_logits.gather(-1, sorted_idx.argsort(-1))

        # 5. 挑一個
        if do_sample:
            next_token = torch.multinomial(logits.softmax(-1), num_samples=1)
        else:
            next_token = logits.argmax(-1, keepdim=True)

        tokens = torch.cat([tokens, next_token], dim=1)

        if verbose:
            print(f"    step {step:>3}  挑了 token {next_token.item()}")

        if eos_token_id is not None and next_token.item() == eos_token_id:
            break

    return tokens


def compare_with_hf():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    model.eval()

    prompt = "The future of artificial intelligence is"
    ids = tok(prompt, return_tensors="pt").input_ids

    print(f"  prompt: {prompt}\n")

    # ── Greedy：兩邊應該完全一樣 ──
    mine = my_generate(model, ids, max_new_tokens=20, do_sample=False)
    hf = model.generate(ids, max_new_tokens=20, do_sample=False,
                        pad_token_id=tok.eos_token_id)

    print("  [Greedy]")
    print(f"    我的  {tok.decode(mine[0], skip_special_tokens=True)}")
    print(f"    HF    {tok.decode(hf[0], skip_special_tokens=True)}")
    print(f"    完全一致：{torch.equal(mine, hf)}")

    print("""
  ★ 一模一樣。所以 model.generate() 不是黑盒子，
    它就是「跑模型 -> 過濾 logits -> 挑一個 -> 接上去 -> 重複」這個迴圈。
""")

    # ── 不同參數的效果 ──
    print("  [不同參數的效果]")
    configs = [
        ("greedy", dict(do_sample=False)),
        ("T=0.7, top_p=0.9", dict(do_sample=True, temperature=0.7, top_p=0.9)),
        ("T=1.3, top_k=50", dict(do_sample=True, temperature=1.3, top_k=50)),
        ("greedy + rep_penalty=1.2", dict(do_sample=False, repetition_penalty=1.2)),
    ]
    for name, kwargs in configs:
        torch.manual_seed(0)
        out = my_generate(model, ids, max_new_tokens=25, **kwargs)
        text = tok.decode(out[0], skip_special_tokens=True)
        print(f"\n    {name}")
        print(f"      {text}")

    print("""
  觀察
  ────
  greedy 常常會開始重複同一句話（這就是那個「LLM 為什麼一直重複」的問題）。
  加上 repetition_penalty 之後好很多。
  溫度調高會變得更發散，但也更容易胡說。

  ★ 這些參數沒有標準答案，取決於你的任務：
    要準確、可重現 -> greedy 或 beam
    要有變化       -> do_sample=True, temperature=0.7~1.0, top_p=0.9
    一直鬼打牆     -> repetition_penalty=1.1~1.3
""")


def cache_speed():
    """順便看 use_cache 開關的差別。"""
    import time

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    model.eval()
    ids = tok("Once upon a time", return_tensors="pt").input_ids

    print(f"  {'設定':<20}{'生成 50 個 token 耗時'}")
    print("  " + "─" * 48)
    for use_cache in (False, True):
        t0 = time.perf_counter()
        my_generate(model, ids, max_new_tokens=50, use_cache=use_cache)
        print(f"  {'use_cache=' + str(use_cache):<20}{(time.perf_counter()-t0)*1000:>10.1f} ms")


def main():
    try:
        print("─" * 4 + " 8.4.5 自己寫一次 generate() " + "─" * 32)
        compare_with_hf()
        print("─" * 4 + " KV Cache 的效果 " + "─" * 44)
        cache_speed()
    except ImportError:
        print("需要 transformers：pip install transformers")
    except Exception as e:
        print(f"執行失敗：{e}\n可試試 export HF_ENDPOINT=https://hf-mirror.com")


if __name__ == "__main__":
    main()

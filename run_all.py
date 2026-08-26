"""
一鍵煙霧測試：確認所有章節的程式都跑得起來

執行：
    python run_all.py              # 只跑不需要下載模型的部分
    python run_all.py --with-hf    # 連需要下載 HF 模型的一起跑
    python run_all.py --ch 3 7 10  # 只跑指定章節
    python run_all.py --list       # 列出所有測試項目

為什麼需要這支程式
------------------
1. 你把 repo clone 下來之後，先跑這個，就知道環境有沒有問題
2. 你改了 common/ 裡的東西，跑這個確認沒有弄壞別章
3. 你在別台機器（Colab、雲端 GPU）重建環境時，這是最快的驗收
"""
import argparse
import importlib
import io
import sys
import time
import traceback
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

OK, FAIL, SKIP = "[ OK ]", "[FAIL]", "[SKIP]"

# (章節, 模組路徑, 需要 torch, 需要下載 HF 模型)
TESTS = [
    (1, "ch01_environment.src.why_python", True, False),
    (1, "ch01_environment.src.env_report", False, False),
    (1, "ch01_environment.src.first_pipeline", True, True),

    (2, "ch02_python_basics.src.basics", False, False),
    (2, "ch02_python_basics.src.containers", False, False),
    (2, "ch02_python_basics.src.oop", False, False),
    (2, "ch02_python_basics.src.dataflow", False, False),

    (3, "ch03_dnn.src.neuron", True, False),
    (3, "ch03_dnn.src.activations", False, False),
    (3, "ch03_dnn.src.losses", False, False),
    (3, "ch03_dnn.src.backprop_manual", False, False),
    (3, "ch03_dnn.src.dnn_numpy", False, False),
    (3, "ch03_dnn.src.dnn_torch", True, False),

    (4, "ch04_cnn.src.conv_numpy", False, False),
    (4, "ch04_cnn.src.conv_params", False, False),
    (4, "ch04_cnn.src.data", True, False),
    (4, "ch04_cnn.src.textcnn", True, False),
    (4, "ch04_cnn.src.image_cnn", True, False),

    (5, "ch05_rnn.src.rnn_manual", False, False),
    (5, "ch05_rnn.src.rnn_scratch", True, False),
    (5, "ch05_rnn.src.gradient_vanish", True, False),
    (5, "ch05_rnn.src.packed", True, False),
    (5, "ch05_rnn.src.models", True, False),

    (6, "ch06_seq2seq_attention.src.data", False, False),
    (6, "ch06_seq2seq_attention.src.seq2seq", True, False),
    (6, "ch06_seq2seq_attention.src.attention", True, False),
    (6, "ch06_seq2seq_attention.src.seq2seq_attn", True, False),
    (6, "ch06_seq2seq_attention.src.decoding", True, False),

    (7, "ch07_transformer.src.attention", True, False),
    (7, "ch07_transformer.src.multihead", True, False),
    (7, "ch07_transformer.src.positional", True, False),
    (7, "ch07_transformer.src.masks", True, False),
    (7, "ch07_transformer.src.blocks", True, False),
    (7, "ch07_transformer.src.transformer", True, False),

    (8, "ch08_bert_gpt.src.kv_cache", True, False),
    (8, "ch08_bert_gpt.src.bert_anatomy", True, True),
    (8, "ch08_bert_gpt.src.gpt2_anatomy", True, True),
    (8, "ch08_bert_gpt.src.generate_scratch", True, True),

    (9, "ch09_tokenizer_embedding.src.bpe_scratch", False, False),
    (9, "ch09_tokenizer_embedding.src.wordpiece", False, False),
    (9, "ch09_tokenizer_embedding.src.embedding", True, True),
    (9, "ch09_tokenizer_embedding.src.tokenizer_play", True, True),
    (9, "ch09_tokenizer_embedding.src.sentence_vector", True, True),

    (10, "ch10_modern_llm.src.rmsnorm", True, False),
    (10, "ch10_modern_llm.src.swiglu", True, False),
    (10, "ch10_modern_llm.src.rope", True, False),
    (10, "ch10_modern_llm.src.gqa", True, False),
    (10, "ch10_modern_llm.src.moe", True, False),
    (10, "ch10_modern_llm.src.long_context", True, False),
    (10, "ch10_modern_llm.src.mini_llama", True, False),

    (11, "ch11_alignment.src.three_stages", False, False),
    (11, "ch11_alignment.src.sft", True, False),
    (11, "ch11_alignment.src.reward_model", True, False),
    (11, "ch11_alignment.src.ppo_math", True, False),
    (11, "ch11_alignment.src.dpo", True, False),
    (11, "ch11_alignment.src.grpo", True, False),

    (12, "ch12_lora.src.memory_math", False, False),
    (12, "ch12_lora.src.lora_scratch", True, False),
    (12, "ch12_lora.src.inject", True, False),
    (12, "ch12_lora.src.hyperparams", False, False),
    (12, "ch12_lora.src.qlora", True, False),
    (12, "ch12_lora.src.merge", True, False),
]


def has_torch():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def run_one(module_path, verbose=False):
    """import 模組並呼叫它的 main()（或 demo()）。輸出吞掉，只看有沒有爆炸。"""
    t0 = time.perf_counter()
    buf = io.StringIO()
    try:
        mod = importlib.import_module(module_path)
        entry = getattr(mod, "main", None) or getattr(mod, "demo", None)
        if entry is None:
            return True, time.perf_counter() - t0, "（沒有 main()，只測 import）"
        with redirect_stdout(buf):
            entry()
        return True, time.perf_counter() - t0, ""
    except Exception as e:
        detail = traceback.format_exc() if verbose else f"{type(e).__name__}: {e}"
        return False, time.perf_counter() - t0, detail


def main():
    ap = argparse.ArgumentParser(description="全書程式煙霧測試")
    ap.add_argument("--ch", type=int, nargs="+", default=None, help="只跑指定章節")
    ap.add_argument("--with-hf", action="store_true", help="連需要下載模型的一起跑")
    ap.add_argument("--list", action="store_true", help="只列出項目不執行")
    ap.add_argument("-v", "--verbose", action="store_true", help="失敗時印完整 traceback")
    args = ap.parse_args()

    tests = TESTS
    if args.ch:
        tests = [t for t in tests if t[0] in args.ch]

    if args.list:
        for ch, mod, need_torch, need_hf in tests:
            tags = []
            if need_torch:
                tags.append("torch")
            if need_hf:
                tags.append("下載模型")
            print(f"  第 {ch:>2} 章  {mod:<48}{'  '.join(tags)}")
        print(f"\n  共 {len(tests)} 個項目")
        return

    torch_ok = has_torch()
    print("=" * 78)
    print(" 全書程式煙霧測試")
    print("=" * 78)
    print(f"  PyTorch {'已安裝' if torch_ok else '未安裝（相關項目會跳過）'}")
    print(f"  需要下載模型的項目：{'一起跑' if args.with_hf else '跳過（加 --with-hf 才跑）'}")
    print(f"  共 {len(tests)} 個項目\n")

    passed, failed, skipped = [], [], []
    current_ch = None

    for ch, mod, need_torch, need_hf in tests:
        if ch != current_ch:
            current_ch = ch
            print(f"\n── 第 {ch} 章 " + "─" * 62)

        short = mod.split(".", 1)[-1]

        if need_torch and not torch_ok:
            print(f"  {SKIP} {short:<44}需要 PyTorch")
            skipped.append(mod)
            continue
        if need_hf and not args.with_hf:
            print(f"  {SKIP} {short:<44}需要下載模型")
            skipped.append(mod)
            continue

        ok, elapsed, detail = run_one(mod, args.verbose)
        if ok:
            note = detail or f"{elapsed:.2f}s"
            print(f"  {OK} {short:<44}{note}")
            passed.append(mod)
        else:
            print(f"  {FAIL} {short:<44}{elapsed:.2f}s")
            print(f"         {detail.splitlines()[-1] if not args.verbose else ''}")
            if args.verbose:
                for line in detail.splitlines():
                    print(f"         {line}")
            failed.append((mod, detail))

    print("\n" + "=" * 78)
    print(f"  通過 {len(passed)}　失敗 {len(failed)}　跳過 {len(skipped)}")
    print("=" * 78)

    if failed:
        print("\n  失敗清單：")
        for mod, detail in failed:
            print(f"    {mod}")
            print(f"      {detail.splitlines()[-1]}")
        print("\n  加上 -v 可以看完整的錯誤訊息。")
        sys.exit(1)

    if skipped:
        print("""
  有項目被跳過。想全部跑完：
      pip install -e ".[all]"
      python run_all.py --with-hf
""")
    else:
        print("\n  全部通過。\n")


if __name__ == "__main__":
    main()

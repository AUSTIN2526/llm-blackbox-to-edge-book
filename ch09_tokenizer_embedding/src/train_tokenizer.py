"""
9.3.2　訓練自己的 Tokenizer

什麼時候需要自己訓練？
  1. 你的領域有大量專有名詞（醫療、法律、程式碼）
  2. 你的語言在現有 tokenizer 裡效率很差
  3. 你要從零預訓練一個模型

執行：
    python -m ch09_tokenizer_embedding.src.train_tokenizer
    python -m ch09_tokenizer_embedding.src.train_tokenizer --vocab-size 500
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# 一份小小的中文技術語料，實務上你要用幾百 MB 起跳
CORPUS = [
    "深度學習是機器學習的一個分支，使用多層神經網路。",
    "Transformer 架構徹底改變了自然語言處理領域。",
    "注意力機制讓模型可以關注輸入序列的不同部分。",
    "預訓練模型可以透過微調適應下游任務。",
    "LoRA 是一種參數高效的微調方法，只訓練低秩矩陣。",
    "梯度下降是最基本的最佳化演算法。",
    "反向傳播使用鏈鎖法則計算梯度。",
    "詞嵌入把離散的詞彙對應到連續的向量空間。",
    "自注意力機制的複雜度是序列長度的平方。",
    "殘差連接讓深層網路的梯度可以順利傳遞。",
    "層正規化在同一個樣本內對所有特徵做正規化。",
    "位置編碼補上了自注意力缺少的順序資訊。",
    "旋轉位置編碼在長文本上有更好的外推能力。",
    "分組查詢注意力可以大幅減少 KV 快取的記憶體用量。",
    "混合專家模型可以在不增加計算量的情況下擴大參數量。",
    "監督式微調讓模型學會遵循指令的格式。",
    "人類回饋強化學習讓模型的輸出更符合人類偏好。",
    "直接偏好最佳化省去了訓練獎勵模型的步驟。",
    "量化技術可以把模型壓縮到更小的記憶體占用。",
    "知識蒸餾用大模型的輸出來訓練小模型。",
] * 20      # 重複幾次，讓 BPE 統計得出來


def train_with_tokenizers(vocab_size=500, out_dir=None):
    """用 Hugging Face 的 tokenizers 套件訓練一個 BPE tokenizer。"""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from tokenizers.normalizers import NFKC, Sequence

    tok = Tokenizer(models.BPE(unk_token="<unk>"))

    # 1. Normalizer：清洗文字（全形轉半形等）
    #    第 2 章章末專案的 Normalize 步驟，在真實流程裡就是併進這裡
    tok.normalizer = Sequence([NFKC()])

    # 2. Pre-tokenizer：先粗切一次
    #    ByteLevel 會把空白編碼成 Ġ，這樣切分完全可逆
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    # 3. Trainer：真正的 BPE 訓練
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<unk>", "<s>", "</s>", "<mask>"],
        min_frequency=2,
        show_progress=False,
    )
    tok.train_from_iterator(CORPUS, trainer=trainer)

    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        tok.save(str(out / "tokenizer.json"))
        print(f"  已存到 {out / 'tokenizer.json'}")

    return tok


def evaluate(tok, name="自訓練"):
    """評估 tokenizer 的品質：壓縮率、是否可逆。"""
    tests = [
        "深度學習是機器學習的一個分支。",
        "LoRA 是一種參數高效的微調方法。",
        "這是訓練語料裡沒有的句子，用來測試泛化能力。",
        "Transformer 的自注意力機制。",
    ]

    print(f"\n  【{name}】")
    print(f"  {'原文':<34}{'字數':<8}{'token 數':<12}{'壓縮率'}")
    print("  " + "─" * 66)

    total_chars, total_tokens = 0, 0
    for text in tests:
        enc = tok.encode(text)
        n = len(enc.ids)
        total_chars += len(text)
        total_tokens += n
        print(f"  {text:<34}{len(text):<8}{n:<12}{len(text)/n:.2f}")

    print(f"\n  整體壓縮率 {total_chars/total_tokens:.2f} 字/token（越高越好）")

    # 可逆性檢查
    text = tests[0]
    enc = tok.encode(text)
    dec = tok.decode(enc.ids)
    print(f"\n  可逆性檢查")
    print(f"    原文  {text}")
    print(f"    還原  {dec}")
    print(f"    一致  {text == dec}")

    print(f"\n  切分範例")
    for text in tests[:2]:
        print(f"    {text}")
        print(f"      -> {tok.encode(text).tokens}")


def compare_with_pretrained():
    """跟現成的 tokenizer 比壓縮率。"""
    from transformers import AutoTokenizer

    tests = [
        "深度學習是機器學習的一個分支。",
        "LoRA 是一種參數高效的微調方法。",
        "Transformer 的自注意力機制。",
    ]

    print(f"\n  {'Tokenizer':<28}{'詞彙表':<12}{'總 token 數':<14}{'壓縮率'}")
    print("  " + "─" * 66)

    total_chars = sum(len(t) for t in tests)
    for name in ["gpt2", "bert-base-chinese", "bert-base-uncased"]:
        try:
            tok = AutoTokenizer.from_pretrained(name)
            n = sum(len(tok.tokenize(t)) for t in tests)
            print(f"  {name:<28}{tok.vocab_size:<12,}{n:<14}{total_chars/n:.2f}")
        except Exception:
            print(f"  {name:<28}（載入失敗，可能是網路問題）")

    print("""
  ★ 針對特定領域訓練的 tokenizer，在那個領域上壓縮率會明顯比較好。

    但要注意：換 tokenizer 就等於換了一套詞彙表，
    **原本的預訓練權重就完全用不了了**。
    所以除非你要從零預訓練，否則不要隨便換 tokenizer。

    實務上更常見的做法是「擴充詞彙表」：
    保留原本的，只加上你的領域專有名詞，然後重新訓練 Embedding 層。
""")


def when_to_train():
    print("""
  什麼時候該自己訓練 tokenizer
  ────────────────────────────

  該訓練
    ✓ 你要從零預訓練一個模型
    ✓ 你的語言在現有 tokenizer 裡壓縮率很糟（例如泰文、緬甸文）
    ✓ 你處理的是高度專業的領域文本（蛋白質序列、化學式、程式碼）

  不該訓練
    ✗ 你只是要微調現成的模型  -> ★ 換 tokenizer 會讓預訓練權重全部作廢
    ✗ 你只是覺得切得不夠漂亮  -> 這通常不影響最終效果
    ✗ 你的資料只有幾 MB       -> 統計量不夠，訓出來會很糟

  折衷做法：擴充詞彙表
    tokenizer.add_tokens(["蛋白質摺疊", "轉錄因子", ...])
    model.resize_token_embeddings(len(tokenizer))

    這樣保留了原本的權重，只是多了一些新 token 要學。
    新加的 token 的 embedding 是隨機初始化的，需要一些資料讓它學起來。
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=500)
    ap.add_argument("--save", default=None, help="存檔目錄")
    args = ap.parse_args()

    try:
        print("─" * 4 + " 訓練自己的 BPE Tokenizer " + "─" * 36)
        print(f"  語料 {len(CORPUS)} 句，目標詞彙表 {args.vocab_size}\n")
        tok = train_with_tokenizers(args.vocab_size, args.save)
        print(f"  訓練完成，實際詞彙表大小 {tok.get_vocab_size()}")

        evaluate(tok)
        compare_with_pretrained()
        when_to_train()
    except ImportError:
        print("需要 tokenizers：pip install tokenizers transformers")
    except Exception as e:
        print(f"執行失敗：{e}")


if __name__ == "__main__":
    main()

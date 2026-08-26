"""
8.1.1 / 8.6　讀原始碼的方法論

書裡 8.5 那五步驟，這裡把它工具化。

執行：
    python -m ch08_bert_gpt.src.source_reader --model bert-base-uncased
    python -m ch08_bert_gpt.src.source_reader --model gpt2 --source GPT2Attention
"""
import argparse
import inspect


def step1_load_and_shape(model_name):
    """第一步，載入模型看看形狀。

    在讀任何原始碼之前，先知道「東西進去長什麼樣、出來長什麼樣」。
    """
    from transformers import AutoModel, AutoTokenizer
    import torch

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    text = "The cat sat on the mat."
    enc = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True, output_attentions=True)

    print(f"  模型 {model_name}")
    print(f"  參數量 {sum(p.numel() for p in model.parameters()):,}\n")
    print(f"  輸入 input_ids           {tuple(enc['input_ids'].shape)}")
    print(f"  輸出 last_hidden_state   {tuple(out.last_hidden_state.shape)}")
    print(f"  hidden_states 有 {len(out.hidden_states)} 層（含 embedding 輸出）")
    print(f"  attentions 有 {len(out.attentions)} 層，"
          f"每層形狀 {tuple(out.attentions[0].shape)}")
    return model, tok


def step2_print_structure(model, max_depth=2):
    """第二步，印出模組樹。

    直接 print(model) 太長，這裡只印前幾層，先看骨架。
    """
    print("\n  模組樹（只印前兩層）")
    for name, module in model.named_children():
        print(f"    {name:<20}{type(module).__name__}")
        if max_depth > 1:
            for sub_name, sub in module.named_children():
                n = sum(p.numel() for p in sub.parameters())
                extra = ""
                if hasattr(sub, "__len__"):
                    try:
                        extra = f"  ({len(sub)} 個)"
                    except TypeError:
                        pass
                print(f"      {sub_name:<18}{type(sub).__name__:<28}{n:>12,}{extra}")


def step3_param_table(model, top=15):
    """第三步，看參數都花在哪裡。

    這一步會直接告訴你「哪個模組最重要」——通常最肥的那幾個就是主角。
    """
    from collections import defaultdict

    groups = defaultdict(int)
    for name, p in model.named_parameters():
        # 把 layer.0 / layer.1 這種歸成同一組
        key = ".".join(part for part in name.split(".") if not part.isdigit())
        groups[key] += p.numel()

    total = sum(groups.values())
    print(f"\n  參數量前 {top} 名（已合併同名層）")
    print(f"    {'模組':<52}{'參數量':<16}{'佔比'}")
    print("    " + "─" * 78)
    for name, n in sorted(groups.items(), key=lambda x: -x[1])[:top]:
        print(f"    {name:<52}{n:<16,}{n/total:.2%}")


def step4_print_source(obj, lines=None):
    """第四步，用 inspect 直接印原始碼。

    ★ 這是這一章最重要的工具。
      不用開瀏覽器、不用怕看錯版本 —— 你電腦裡那份永遠是對的。
    """
    try:
        src = inspect.getsource(obj)
        path = inspect.getsourcefile(obj)
        lineno = inspect.getsourcelines(obj)[1]
    except (TypeError, OSError) as e:
        print(f"  取不到原始碼：{e}")
        return

    print(f"\n  檔案 {path}")
    print(f"  行號 {lineno}")
    print("  " + "─" * 76)

    body = src.splitlines()
    if lines:
        body = body[:lines]
        truncated = True
    else:
        truncated = False

    for i, line in enumerate(body, start=lineno):
        print(f"  {i:>5} | {line}")
    if truncated:
        print("  ... （只顯示前 %d 行，拿掉 --lines 看完整版）" % lines)


def step5_find_class(model_name, class_name):
    """在模型所屬的模組裡找一個類別。"""
    import importlib

    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_name)
    model_type = cfg.model_type

    for mod_path in (f"transformers.models.{model_type}.modeling_{model_type}",
                     "transformers"):
        try:
            mod = importlib.import_module(mod_path)
            if hasattr(mod, class_name):
                return getattr(mod, class_name)
        except ImportError:
            continue
    return None


def methodology():
    print("""
  8.6　讀原始碼的方法論

  很多人打開 modeling_bert.py 看到兩千行就關掉了。其實有方法。

  五個步驟
  ────────
  1. 先看形狀，不看程式碼
     input 進去什麼形狀、output 出來什麼形狀。先建立輸入輸出的直覺。

  2. 印模組樹，看骨架
     print(model) 或 named_children()，先知道有哪些零件、怎麼組的。

  3. 看參數量分布
     最肥的模組就是主角。BERT 裡 Embedding 和 FFN 最大，
     這直接對應第 7 章說的「FFN 佔三分之二參數」。

  4. 用 inspect 印原始碼
         import inspect
         print(inspect.getsource(model.encoder.layer[0].attention.self.forward))
         print(inspect.getsourcefile(BertSelfAttention))

     ★ 第二行會印出檔案的真實路徑，用編輯器打開它，
       就是你正在跑的那一份原始碼。
       你電腦裡那份永遠是對的，網路上那份不一定。

  5. 動手算一次，跟 HF 比對
     這是最關鍵的一步。你以為看懂了，算一次才知道有沒有真懂。
     bert_anatomy.py 就在做這件事。

  三個常見的閱讀陷阱
  ──────────────────
  1. 版本不一樣。GitHub main 分支跟你 pip 裝的版本可能差很多。
  2. 被工程細節淹沒。HF 為了支援各種硬體、各種 attention 實作，
     一個 forward 裡有五個 if/else。先找主線，分支之後再看。
  3. 命名誤導。GPT-2 的 Conv1D 不是卷積（8.4.1），
     BertLayer 的 intermediate/output 其實就是 FFN 的兩半。
""")


def main():
    ap = argparse.ArgumentParser(description="HF 原始碼閱讀工具")
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--source", default=None, help="要印原始碼的類別名，例如 BertSelfAttention")
    ap.add_argument("--lines", type=int, default=None)
    ap.add_argument("--methodology", action="store_true", help="只印方法論")
    args = ap.parse_args()

    if args.methodology:
        methodology()
        return

    try:
        print("─" * 4 + " 第一步：看形狀 " + "─" * 44)
        model, tok = step1_load_and_shape(args.model)

        print("\n" + "─" * 4 + " 第二步：模組樹 " + "─" * 44)
        step2_print_structure(model)

        print("\n" + "─" * 4 + " 第三步：參數量分布 " + "─" * 40)
        step3_param_table(model)

        if args.source:
            print("\n" + "─" * 4 + f" 第四步：{args.source} 原始碼 " + "─" * 30)
            cls = step5_find_class(args.model, args.source)
            if cls is None:
                print(f"  找不到 {args.source}")
            else:
                step4_print_source(cls, args.lines)

        methodology()
    except ImportError:
        print("需要 transformers：pip install transformers")
    except Exception as e:
        print(f"執行失敗：{e}")
        print("常見原因是連不到 Hugging Face，可以試試：")
        print("    export HF_ENDPOINT=https://hf-mirror.com")


if __name__ == "__main__":
    main()

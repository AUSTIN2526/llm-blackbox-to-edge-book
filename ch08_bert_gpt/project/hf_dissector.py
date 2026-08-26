"""
第 8 章　章末專案：Hugging Face 原始碼解剖工具箱
=================================================

做什麼
------
一支可以解剖任何 HF 模型的工具。給它一個模型名字，它會：

  1. 印出模組樹和參數量分布（哪個模組最肥）
  2. 對照第 7 章你自己寫的元件，告訴你誰對應誰
  3. 手算第一層的 Attention，跟 HF 輸出比對
  4. 選擇性印出關鍵類別的原始碼
  5. 診斷這個模型用的是哪些技術（Pre/Post-LN、位置編碼、有沒有 weight tying⋯）

為什麼值得做
------------
這支工具你之後每次遇到新模型都用得到。
第 10 章要拆 LLaMA 和 Qwen 的時候，直接拿它來跑就好。

執行
----
    python ch08_bert_gpt/project/hf_dissector.py bert
    python ch08_bert_gpt/project/hf_dissector.py gpt2
    python ch08_bert_gpt/project/hf_dissector.py --model distilbert-base-uncased
    python ch08_bert_gpt/project/hf_dissector.py gpt2 --show-source GPT2Attention
    python ch08_bert_gpt/project/hf_dissector.py compare      # BERT vs GPT-2 對照表
"""
import argparse
import inspect
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

PRESETS = {"bert": "bert-base-uncased", "gpt2": "gpt2",
           "distilbert": "distilbert-base-uncased", "roberta": "roberta-base"}


# ─────────────────────────────────────────────────────────
# 1. 模組樹與參數分布
# ─────────────────────────────────────────────────────────
def show_tree(model, max_depth=2):
    print("── 模組樹 " + "─" * 56)
    def walk(module, prefix="", depth=0):
        if depth > max_depth:
            return
        for name, child in module.named_children():
            n = sum(p.numel() for p in child.parameters())
            size = ""
            try:
                size = f"  [{len(child)} 個]" if hasattr(child, "__len__") else ""
            except TypeError:
                pass
            print(f"  {prefix}{name:<24}{type(child).__name__:<30}{n:>14,}{size}")
            # ModuleList 只展開第一個，不然會印一百層
            if isinstance(child, torch.nn.ModuleList):
                if len(child) > 0:
                    walk(child[0], prefix + "  ", depth + 1)
            else:
                walk(child, prefix + "  ", depth + 1)
    walk(model)


def show_params(model, top=12):
    print("\n── 參數量分布（合併同名層） " + "─" * 38)
    groups = defaultdict(int)
    for name, p in model.named_parameters():
        key = ".".join(x for x in name.split(".") if not x.isdigit())
        groups[key] += p.numel()

    total = sum(groups.values())
    print(f"  {'模組':<54}{'參數量':<16}{'佔比'}")
    print("  " + "─" * 80)
    for name, n in sorted(groups.items(), key=lambda x: -x[1])[:top]:
        bar = "█" * int(n / total * 40)
        print(f"  {name:<54}{n:<16,}{n/total:>6.2%} {bar}")
    print(f"  {'總計':<54}{total:<16,}")


# ─────────────────────────────────────────────────────────
# 2. 對照第 7 章
# ─────────────────────────────────────────────────────────
def show_mapping(model_type):
    print("\n── 對照你在第 7 章寫的元件 " + "─" * 40)
    mappings = {
        "bert": [
            ("你的 TransformerEncoder", "BertModel"),
            ("你的 EncoderBlock", "BertLayer"),
            ("你的 MultiHeadAttention", "BertSelfAttention + BertSelfOutput"),
            ("你的 FeedForward", "BertIntermediate + BertOutput"),
            ("你的 nn.LayerNorm", "BertLayer 裡的 LayerNorm（Post-LN）"),
            ("你的 LearnedPositionalEncoding", "BertEmbeddings.position_embeddings"),
        ],
        "gpt2": [
            ("你的 TransformerDecoder", "GPT2Model"),
            ("你的 DecoderBlock（去掉 Cross-Attn）", "GPT2Block"),
            ("你的 MultiHeadAttention", "GPT2Attention（用 Conv1D，其實是 Linear）"),
            ("你的 FeedForward", "GPT2MLP"),
            ("你的 causal_mask()", "GPT2Attention.bias（register_buffer）"),
            ("你的 lm_head + tie_weights", "GPT2LMHeadModel.lm_head（跟 wte 共用）"),
        ],
    }
    rows = mappings.get(model_type, [])
    if not rows:
        print("  （這個模型沒有預設的對照表，可以自己用模組樹比對）")
        return
    print(f"  {'第 7 章你寫的':<44}{'Hugging Face 的'}")
    print("  " + "─" * 80)
    for a, b in rows:
        print(f"  {a:<44}{b}")


# ─────────────────────────────────────────────────────────
# 3. 技術診斷
# ─────────────────────────────────────────────────────────
def diagnose(model):
    print("\n── 技術診斷 " + "─" * 54)
    cfg = model.config
    findings = []

    # 位置編碼
    has_learned_pos = any("position_embeddings" in n for n, _ in model.named_parameters())
    has_rope = any("rotary" in n.lower() or "inv_freq" in n.lower()
                   for n, _ in model.named_buffers())
    if has_rope:
        findings.append(("位置編碼", "RoPE（旋轉位置編碼）", "第 7.4.4 / 第 10.2.3"))
    elif has_learned_pos:
        max_pos = getattr(cfg, "max_position_embeddings", getattr(cfg, "n_positions", "?"))
        findings.append(("位置編碼", f"學習式，上限 {max_pos}", "第 7.4.3"))
    else:
        findings.append(("位置編碼", "正弦或其他", "第 7.4.2"))

    # LayerNorm 種類
    norm_types = {type(m).__name__ for m in model.modules()
                  if "norm" in type(m).__name__.lower()}
    findings.append(("正規化", ", ".join(sorted(norm_types)) or "未偵測到", "第 7.5.3"))

    # Pre-LN vs Post-LN（用命名慣例猜）
    names = [n for n, _ in model.named_modules()]
    if any(n.endswith("ln_1") or n.endswith("input_layernorm") for n in names):
        findings.append(("LN 位置", "Pre-LN（現代主流）", "第 7.5.4"))
    elif any("attention.output.LayerNorm" in n for n in names):
        findings.append(("LN 位置", "Post-LN（原始論文）", "第 7.5.4"))

    # 注意力頭數與 GQA
    n_head = getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", None))
    n_kv = getattr(cfg, "num_key_value_heads", None)
    if n_kv and n_kv != n_head:
        findings.append(("注意力", f"GQA：{n_head} 個 Q 頭共用 {n_kv} 組 KV", "第 10.3"))
    elif n_head:
        findings.append(("注意力", f"標準 MHA，{n_head} 個頭", "第 7.3"))

    # 激活函數
    act = getattr(cfg, "hidden_act", getattr(cfg, "activation_function", None))
    if act:
        note = "第 10.2.2（SwiGLU 家族）" if "silu" in str(act) or "swi" in str(act) else "第 7.5.1"
        findings.append(("FFN 激活", str(act), note))

    # Weight tying
    try:
        tied = (model.get_output_embeddings() is not None and
                model.get_output_embeddings().weight.data_ptr() ==
                model.get_input_embeddings().weight.data_ptr())
        findings.append(("權重綁定", "有（省下一大筆參數）" if tied else "沒有", "第 8.4"))
    except Exception:
        pass

    print(f"  {'項目':<14}{'偵測結果':<44}{'對應章節'}")
    print("  " + "─" * 76)
    for k, v, ref in findings:
        print(f"  {k:<14}{v:<44}{ref}")


# ─────────────────────────────────────────────────────────
# 4. 手算驗證
# ─────────────────────────────────────────────────────────
@torch.no_grad()
def verify_attention(model, tok):
    """自己算第一層 Attention，跟 HF 比。"""
    print("\n── 手算驗證（第一層 Self-Attention） " + "─" * 30)

    enc = tok("The cat sat on the mat.", return_tensors="pt")
    ids = enc["input_ids"]

    # 找第一個 attention 模組
    attn_module = None
    for name, m in model.named_modules():
        if type(m).__name__.endswith("SelfAttention") or type(m).__name__.endswith("Attention"):
            if hasattr(m, "query") or hasattr(m, "c_attn"):
                attn_module = m
                break

    if attn_module is None:
        print("  找不到可解析的 attention 模組，跳過")
        return

    base = model.base_model if hasattr(model, "base_model") else model
    emb_module = base.get_input_embeddings()

    # 取得進入第一層之前的 hidden state
    out = model(**enc, output_hidden_states=True)
    x = out.hidden_states[0]

    cfg = model.config
    H = getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", 12))
    D = getattr(cfg, "hidden_size", getattr(cfg, "n_embd", 768))
    dk = D // H

    if hasattr(attn_module, "query"):        # BERT 風格
        q, k, v = attn_module.query(x), attn_module.key(x), attn_module.value(x)
    else:                                     # GPT-2 風格（Conv1D 一次算三份）
        q, k, v = attn_module.c_attn(x).split(D, dim=2)

    def split(t):
        B, n, _ = t.shape
        return t.view(B, n, H, dk).transpose(1, 2)

    qh, kh, vh = split(q), split(k), split(v)
    scores = qh @ kh.transpose(-2, -1) / math.sqrt(dk)

    is_causal = hasattr(attn_module, "bias") or "GPT" in type(model).__name__
    if is_causal:
        n = x.size(1)
        m = torch.tril(torch.ones(n, n, dtype=torch.bool))
        scores = scores.masked_fill(~m, float("-inf"))

    weights = scores.softmax(-1)
    ctx = (weights @ vh).transpose(1, 2).contiguous().view(x.size(0), x.size(1), D)

    print(f"  自己算出來的 context 形狀 {tuple(ctx.shape)}")
    print(f"  注意力權重形狀           {tuple(weights.shape)}")
    print(f"  每列加總                 {weights[0,0,0].sum():.6f}  (Softmax 保證是 1)")
    print(f"  是否為 causal            {is_causal}")

    # 跟 HF 的完整 attention 輸出比（BERT 可以直接比，GPT-2 因為包了輸出投影，比形狀）
    if hasattr(attn_module, "query"):
        hf_out = attn_module(x)[0]
        diff = (ctx - hf_out).abs().max()
        print(f"  跟 HF 比對最大差距       {diff:.2e}  "
              f"{'★ 完全一致' if diff < 1e-4 else '有落差（可能是版本差異）'}")

    print("""
  ★ 你剛剛用第 7 章的公式 softmax(QK^T/sqrt(dk))V，
    手算出了一個真實預訓練模型的內部狀態。

    這就是這一章的意義：把「論文」和「你電腦裡跑的東西」接起來。
""")


# ─────────────────────────────────────────────────────────
# 5. 原始碼
# ─────────────────────────────────────────────────────────
def show_source(model, class_name, lines=None):
    print(f"\n── {class_name} 原始碼 " + "─" * 44)
    target = None
    for _, m in model.named_modules():
        if type(m).__name__ == class_name:
            target = type(m)
            break
    if target is None:
        import importlib
        try:
            mod = importlib.import_module(
                f"transformers.models.{model.config.model_type}."
                f"modeling_{model.config.model_type}")
            target = getattr(mod, class_name, None)
        except ImportError:
            pass

    if target is None:
        print(f"  找不到 {class_name}")
        avail = sorted({type(m).__name__ for _, m in model.named_modules()})
        print(f"  可選：{', '.join(avail[:20])}")
        return

    print(f"  檔案 {inspect.getsourcefile(target)}")
    src = inspect.getsource(target).splitlines()
    start = inspect.getsourcelines(target)[1]
    show = src[:lines] if lines else src
    for i, line in enumerate(show, start=start):
        print(f"  {i:>5} | {line}")
    if lines and len(src) > lines:
        print(f"  ... 還有 {len(src)-lines} 行")


# ─────────────────────────────────────────────────────────
# 對照表
# ─────────────────────────────────────────────────────────
def compare_table(args):
    print("""
=====================================================================
 8.5.1　BERT 與 GPT-2 的五個差異（原始碼層面）
=====================================================================

  ┌──────────────┬────────────────────────┬──────────────────────────────┐
  │              │ BERT                   │ GPT-2                        │
  ├──────────────┼────────────────────────┼──────────────────────────────┤
  │ 1 注意力方向 │ 雙向，只遮 padding     │ ★ 單向，多一個 causal mask   │
  │ 2 LN 位置    │ Post-LN                │ ★ Pre-LN                     │
  │ 3 線性層     │ nn.Linear              │ ★ Conv1D（其實就是 Linear）  │
  │ 4 輸出頭     │ Pooler 取 [CLS] 做分類 │ lm_head 預測下一個字         │
  │ 5 權重綁定   │ 沒有                   │ ★ lm_head 跟 wte 共用權重    │
  ├──────────────┼────────────────────────┼──────────────────────────────┤
  │ 位置編碼     │ 學習式，上限 512       │ 學習式，上限 1024            │
  │ 預訓練任務   │ MLM + NSP              │ 預測下一個字（CLM）          │
  │ 擅長         │ 理解、分類、抽取       │ 生成                         │
  │ 不能做       │ ★ 不能生成             │ 理解類任務稍弱               │
  └──────────────┴────────────────────────┴──────────────────────────────┘

  ★ 第 1 點是根本差異，其他四點都只是工程選擇。

    一個 causal mask 的差別，決定了兩條完全不同的技術路線。
    而最後贏的是 GPT 那條（第 7.7.2 講過三個理由）。

=====================================================================
 8.6　讀原始碼的方法論（五步驟）
=====================================================================

  1. 先看形狀，不看程式碼        建立輸入輸出的直覺
  2. 印模組樹，看骨架            知道有哪些零件
  3. 看參數量分布                最肥的就是主角
  4. 用 inspect 印原始碼         ★ 你電腦裡那份永遠是對的
  5. 動手算一次，跟 HF 比對      ★ 這一步才知道有沒有真懂

  ★ 三個閱讀陷阱
    版本不一樣、被工程細節淹沒、命名誤導（Conv1D 不是卷積）
""")


# ─────────────────────────────────────────────────────────
def dissect(args):
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    name = args.model or PRESETS.get(args.preset, args.preset)
    print("=" * 76)
    print(f" 解剖 {name}")
    print("=" * 76 + "\n")

    tok = AutoTokenizer.from_pretrained(name)
    try:
        model = AutoModelForCausalLM.from_pretrained(name)
    except Exception:
        model = AutoModel.from_pretrained(name)
    model.eval()

    total = sum(p.numel() for p in model.parameters())
    print(f"  類別 {type(model).__name__}")
    print(f"  參數 {total:,}  （fp16 推論約需 {total*2/1e9:.2f} GB）\n")

    show_tree(model)
    show_params(model)
    show_mapping(model.config.model_type)
    diagnose(model)
    verify_attention(model, tok)

    if args.show_source:
        show_source(model, args.show_source, args.lines)


def main():
    ap = argparse.ArgumentParser(description="Hugging Face 原始碼解剖工具箱")
    ap.add_argument("preset", nargs="?", default="bert",
                    help=f"預設模型：{', '.join(PRESETS)}，或用 compare 看對照表")
    ap.add_argument("--model", default=None, help="任意 HF 模型名稱")
    ap.add_argument("--show-source", default=None, help="要印原始碼的類別名")
    ap.add_argument("--lines", type=int, default=60)
    args = ap.parse_args()

    if args.preset == "compare":
        compare_table(args)
        return

    try:
        dissect(args)
    except ImportError:
        print("需要 transformers：pip install transformers")
    except Exception as e:
        print(f"執行失敗：{e}")
        print("常見原因是連不到 Hugging Face，可以試試：")
        print("    export HF_ENDPOINT=https://hf-mirror.com")


if __name__ == "__main__":
    main()

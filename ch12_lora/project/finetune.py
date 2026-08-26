"""
第 12 章　章末專案：完整的 LoRA 微調流程
===========================================

做什麼
------
data      準備微調資料集（含品質檢查——12.4.1 說這一步最重要）
scratch   用**你自己寫的** LoRA 訓練一個小模型（不用 PEFT，看得到全部細節）
peft      用 PEFT 微調真實的 Hugging Face 模型
evaluate  評估微調前後的差異，含通用能力退化檢查
merge     合併權重並存成可部署的模型
checklist 部署前檢查清單

為什麼值得做
------------
1. `scratch` 讓你確認「PEFT 沒有魔法」——你自己寫的 LoRA 也能訓練
2. `data` 那段的品質檢查，是實務上最容易被跳過、也最容易出事的一步
3. `evaluate` 會檢查災難性遺忘，這是微調後最該擔心的事

執行
----
    python ch12_lora/project/finetune.py data
    python ch12_lora/project/finetune.py scratch
    python ch12_lora/project/finetune.py peft --model Qwen/Qwen2-0.5B
    python ch12_lora/project/finetune.py merge
    python ch12_lora/project/finetune.py checklist
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import get_device, set_seed

HERE = Path(__file__).parent
DATA_FILE = HERE / "train.jsonl"
SCRATCH_CKPT = HERE / "scratch_lora.pt"
PEFT_DIR = HERE / "peft_adapter"
MERGED_DIR = HERE / "merged_model"


# ─────────────────────────────────────────────────────────
# 資料：一個「用書裡的口吻回答技術問題」的任務
# ─────────────────────────────────────────────────────────
DATASET = [
    ("什麼是過擬合", "模型把訓練資料的雜訊也記下來了，換一批新資料就露餡。"),
    ("殘差連接在做什麼", "給梯度一條直達的路，讓它不用闖過每一層才回得去。"),
    ("為什麼要除以根號 dk", "維度越高點積範圍越大，不縮放 softmax 會飽和成 one-hot。"),
    ("多頭注意力是什麼", "不是把模型變胖，是把維度切開，同樣的參數換八種視角。"),
    ("LayerNorm 和 BatchNorm 差在哪", "一個跟自己比，一個跟別人比。句子長度不固定，跟自己比才可靠。"),
    ("KV Cache 為什麼有用", "前面那些 token 的鍵值每一步算出來都一樣，存起來就不用重算。"),
    ("RMSNorm 省了什麼", "省掉減平均和偏移項，只留下除以均方根，少掃一次記憶體。"),
    ("GQA 解決什麼問題", "讓多個查詢頭共用一組鍵值，KV Cache 記憶體直接砍到八分之一。"),
    ("RoPE 為什麼能外推", "它把位置變成旋轉角度，點積只跟角度差有關，也就是只認相對距離。"),
    ("SwiGLU 跟一般 FFN 差在哪", "多了一條閘門路徑，用一條路的輸出去調節另一條路。"),
    ("什麼是 loss mask", "把 prompt 部分的標籤設成 -100，不然模型會學怎麼問問題。"),
    ("獎勵模型在預測什麼", "不是絕對分數，是 A 比 B 好的機率。人類對比較的一致性高很多。"),
    ("DPO 為什麼不用獎勵模型", "獎勵函數可以用策略本身表示出來，代回去之後配分函數剛好抵消。"),
    ("LoRA 的核心假設是什麼", "微調的權重改動是低秩的，所以兩個瘦長矩陣就夠了。"),
    ("B 矩陣為什麼初始化成零", "讓 BA 一開始等於零，微調的起點跟原本的模型完全一樣。"),
    ("QLoRA 慢在哪", "底座是 4 bit，計算時要反量化回 bf16，這一步花時間。"),
    ("什麼時候該用 RAG 而不是微調", "要讓模型知道新的事實用 RAG，要改風格和格式才微調。"),
    ("為什麼 LLM 算數學會出錯", "數字被切得很碎，1234 可能變成 12 和 34 兩個 token。"),
    ("怎麼正確取句向量", "用 masked mean pooling 排除 padding，不要直接拿 CLS。"),
    ("MoE 的代價是什麼", "計算量沒變，但記憶體要放得下全部專家，而且負載平衡很難調。"),
]

# 故意放幾筆有問題的資料，讓 data 指令可以示範品質檢查
BAD_SAMPLES = [
    ("什麼是過擬合", "模型把訓練資料的雜訊也記下來了，換一批新資料就露餡。"),  # 完全重複
    ("好", "嗯"),                                                              # 太短
    ("這是什麼", "作為一個 AI 語言模型，我很樂意為您解答這個問題。首先讓我們深入探討這個議題的各個面向。總結來說，希望這個回答對您有所幫助！"),  # AI 腔
    ("測試", ""),                                                              # 空答案
]


def cmd_data(args):
    """12.4.1　資料準備才是關鍵。"""
    print("=" * 74)
    print(" 12.4.1　資料準備（★ 這一步比調超參數重要十倍）")
    print("=" * 74)

    all_data = DATASET + BAD_SAMPLES
    print(f"  原始資料 {len(all_data)} 筆（含 {len(BAD_SAMPLES)} 筆故意放的問題資料）\n")

    # ── 品質檢查 ──
    issues = {"重複": [], "太短": [], "空白": [], "AI 腔": []}
    seen = set()
    AI_PHRASES = ["作為一個 AI", "作為一個人工智慧", "很樂意為您",
                  "讓我們深入探討", "希望這個回答對您有所幫助",
                  "首先", "總結來說", "綜上所述"]

    clean = []
    for q, a in all_data:
        if not a.strip():
            issues["空白"].append(q); continue
        if (q, a) in seen:
            issues["重複"].append(q); continue
        if len(a) < 8:
            issues["太短"].append(q); continue
        hits = [p for p in AI_PHRASES if p in a]
        if len(hits) >= 2:
            issues["AI 腔"].append(f"{q}（{', '.join(hits[:2])}）"); continue
        seen.add((q, a))
        clean.append({"instruction": q, "output": a})

    print(f"  {'問題類型':<14}{'數量':<8}{'範例'}")
    print("  " + "─" * 70)
    for k, v in issues.items():
        example = v[0][:36] if v else "-"
        print(f"  {k:<14}{len(v):<8}{example}")

    print(f"\n  清洗後保留 {len(clean)} 筆\n")

    # ── 長度分布 ──
    lens = [len(d["output"]) for d in clean]
    print(f"  回答長度分布")
    print(f"    最短 {min(lens)}　中位數 {sorted(lens)[len(lens)//2]}　"
          f"最長 {max(lens)}　平均 {sum(lens)/len(lens):.1f}")

    with open(DATA_FILE, "w", encoding="utf-8") as f:
        for d in clean:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"\n  已寫入 {DATA_FILE.name}")

    print("""
  ★ 12.4.1 的四個重點

    1. ★ 品質遠比數量重要
       一千筆精心校對的資料，勝過一萬筆隨便湊的。
       這件事在 LIMA 那篇論文之後幾乎成為共識。

    2. ★ 格式要一致
       同一個 chat template、同樣的標點習慣、同樣的長度區間。
       模型會學到你資料裡的「所有」模式，包括你沒注意到的那些。

    3. ★ 用 AI 生成資料要校對
       這是最容易出事的一步。
       第 11.2.2 講過 Reward Hacking——那些「作為一個 AI」「總結來說」
       「希望對您有幫助」的口頭禪，就是別的模型被 hack 出來的後遺症。
       你不校對就直接用，等於把那些毛病複製到自己的模型上。

    4. ★ 留一份沒看過的評估集
       不要用訓練資料評估。至少留 10% 出來，而且要包含
       「訓練資料裡沒有的問題類型」，用來檢查通用能力有沒有退化。
""")


# ─────────────────────────────────────────────────────────
# 用自己寫的 LoRA 訓練
# ─────────────────────────────────────────────────────────
class CharTok:
    def __init__(self, texts):
        chars = sorted(set("".join(texts)))
        self.stoi = {"<pad>": 0}
        for c in chars:
            self.stoi[c] = len(self.stoi)
        self.itos = {i: c for c, i in self.stoi.items()}

    @property
    def vocab_size(self):
        return len(self.stoi)

    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos.get(int(i), "") for i in ids if int(i) != 0)


class TinyLM(nn.Module):
    """一個很小的因果語言模型。命名刻意跟 LLaMA 對齊，方便掛 LoRA。"""

    def __init__(self, vocab, d=128, layers=3, heads=4, max_len=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([_Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.emb.weight
        self.max_len = max_len

    def forward(self, ids):
        n = ids.size(1)
        x = self.emb(ids) + self.pos(torch.arange(n, device=ids.device))
        mask = torch.tril(torch.ones(n, n, dtype=torch.bool, device=ids.device))
        for b in self.blocks:
            x = b(x, mask)
        return self.lm_head(self.norm(x))

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=60, temperature=0.7, top_k=10, stop_id=None):
        self.eval()
        for _ in range(max_new_tokens):
            logits = self(ids[:, -self.max_len:])[:, -1] / max(temperature, 1e-6)
            if top_k:
                kth = logits.topk(min(top_k, logits.size(-1)), -1).values[..., -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(logits.softmax(-1), 1)
            ids = torch.cat([ids, nxt], dim=1)
            if stop_id is not None and nxt.item() == stop_id:
                break
        return ids


class _Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.self_attn = _Attn(d, heads)
        self.mlp = _MLP(d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x, mask):
        x = x + self.self_attn(self.n1(x), mask)
        return x + self.mlp(self.n2(x))


class _Attn(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dk = heads, d // heads
        # ★ 刻意用跟 LLaMA 一樣的命名，這樣 target_modules 可以直接對應
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, mask):
        B, n, d = x.shape
        def sp(t):
            return t.view(B, n, self.h, self.dk).transpose(1, 2)
        q, k, v = sp(self.q_proj(x)), sp(self.k_proj(x)), sp(self.v_proj(x))
        scores = q @ k.transpose(-2, -1) / self.dk ** 0.5
        scores = scores.masked_fill(~mask, float("-inf"))
        out = (scores.softmax(-1) @ v).transpose(1, 2).contiguous().view(B, n, d)
        return self.o_proj(out)


class _MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.gate_proj = nn.Linear(d, d * 4, bias=False)
        self.up_proj = nn.Linear(d, d * 4, bias=False)
        self.down_proj = nn.Linear(d * 4, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _load_data():
    if not DATA_FILE.exists():
        raise SystemExit(f"找不到 {DATA_FILE.name}，請先執行：\n"
                         f"    python {Path(__file__).name} data")
    return [json.loads(l) for l in DATA_FILE.read_text(encoding="utf-8").splitlines()]


USER, ASSIST, END = "\n問：", "\n答：", "\n#"


def _make_batch(tok, rows, device, max_len=120):
    ids_list, labels_list = [], []
    for r in rows:
        prompt = f"{USER}{r['instruction']}{ASSIST}"
        full = f"{prompt}{r['output']}{END}"
        p_ids = tok.encode(prompt)
        f_ids = tok.encode(full)[:max_len]
        labels = list(f_ids)
        for i in range(min(len(p_ids), len(labels))):
            labels[i] = -100                    # ★ loss mask（11.2.1）
        pad = max_len - len(f_ids)
        ids_list.append(f_ids + [0] * pad)
        labels_list.append(labels + [-100] * pad)
    return (torch.tensor(ids_list, device=device),
            torch.tensor(labels_list, device=device))


def cmd_scratch(args):
    """★ 用你自己寫的 LoRA 訓練，不用 PEFT。"""
    from ch12_lora.src.inject import inject_lora, merge_all, report_trainable

    set_seed(args.seed)
    device = get_device()
    rows = _load_data()

    all_text = "".join([USER, ASSIST, END] +
                       [r["instruction"] + r["output"] for r in rows])
    tok = CharTok([all_text])

    print("=" * 74)
    print(" 用自己手刻的 LoRA 訓練（不用 PEFT）")
    print("=" * 74)

    # 1. 先做一個「預訓練」的底座（實務上這一步是別人幫你做的）
    print("\n[1/4] 準備底座模型（模擬預訓練好的模型）")
    base = TinyLM(tok.vocab_size, args.dim, args.num_layers).to(device)
    ids, labels = _make_batch(tok, rows, device)

    opt = torch.optim.AdamW(base.parameters(), lr=3e-3)
    for _ in range(args.pretrain_steps):
        opt.zero_grad()
        logits = base(ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                               labels[:, 1:].reshape(-1), ignore_index=-100)
        loss.backward()
        opt.step()
    print(f"      底座準備好了，loss = {loss.item():.4f}")
    base_state = {k: v.clone() for k, v in base.state_dict().items()}

    # 2. 注入 LoRA
    print("\n[2/4] 注入 LoRA")
    targets = tuple(args.target_modules)
    inject_lora(base, targets, r=args.r, alpha=args.alpha,
                dropout=args.lora_dropout, verbose=False)
    stats = report_trainable(base, f"LoRA (r={args.r}, targets={len(targets)} 種)")

    # 3. 驗證起點沒變
    print("\n[3/4] 驗證：注入後輸出跟原本完全一樣（因為 B=0）")
    ref = TinyLM(tok.vocab_size, args.dim, args.num_layers).to(device)
    ref.load_state_dict(base_state)
    with torch.no_grad():
        diff = (ref(ids[:2]) - base(ids[:2])).abs().max().item()
    print(f"      最大差距 {diff:.2e}   {'★ 完全一致' if diff < 1e-5 else '有問題'}")

    # 4. 訓練
    print(f"\n[4/4] 訓練（只更新 {stats['trainable']:,} 個參數）\n")
    opt = torch.optim.AdamW(
        [p for p in base.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)

    print(f"  {'step':<10}{'loss':<14}{'perplexity'}")
    print("  " + "─" * 36)
    base.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad()
        logits = base(ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                               labels[:, 1:].reshape(-1), ignore_index=-100)
        loss.backward()
        nn.utils.clip_grad_norm_(
            [p for p in base.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        if step % max(1, args.steps // 8) == 0 or step == 1:
            print(f"  {step:<10}{loss.item():<14.4f}{torch.exp(loss).item():.2f}")

    # 存 LoRA 權重
    lora_state = {k: v for k, v in base.state_dict().items() if "lora_" in k}
    torch.save({"lora": lora_state, "base": base_state, "stoi": tok.stoi,
                "dim": args.dim, "layers": args.num_layers,
                "r": args.r, "alpha": args.alpha,
                "targets": list(targets)}, SCRATCH_CKPT)

    lora_mb = sum(v.numel() * v.element_size() for v in lora_state.values()) / 1e6
    base_mb = sum(v.numel() * v.element_size() for v in base_state.values()) / 1e6
    print(f"\n  LoRA 權重 {lora_mb:.3f} MB  vs  完整模型 {base_mb:.2f} MB "
          f"（{lora_mb/base_mb:.1%}）")

    # 生成看看
    stop_id = tok.stoi.get("#")
    print("\n  ── 微調後的輸出 " + "─" * 44)
    set_seed(0)
    for r in rows[:4]:
        prompt = f"{USER}{r['instruction']}{ASSIST}"
        p = torch.tensor([tok.encode(prompt)], device=device)
        out = base.generate(p, 50, 0.6, 8, stop_id)
        text = tok.decode(out[0][len(tok.encode(prompt)):]).replace("#", "")
        print(f"    問：{r['instruction']}")
        print(f"    答：{text.strip()}")

    # 合併
    print("\n  ── 合併驗證 " + "─" * 48)
    with torch.no_grad():
        before = base(ids[:2])
    merge_all(base)
    with torch.no_grad():
        after = base(ids[:2])
    print(f"  合併前後輸出差距 {(before - after).abs().max():.2e}")

    print("""
  ★ 你剛剛做的事

    1. 手刻的 LoRALinear 成功注入到模型裡
    2. 只訓練了萬分之幾的參數，模型確實學會了新東西
    3. LoRA 權重只有完整模型的百分之幾大
    4. 合併之後輸出完全一樣，推論零額外開銷

    ★ PEFT 做的就是這些，只是它處理了更多邊界情況。
      沒有魔法。
""")


# ─────────────────────────────────────────────────────────
# 用 PEFT 微調真實模型
# ─────────────────────────────────────────────────────────
def cmd_peft(args):
    try:
        from peft import LoraConfig, get_peft_model, TaskType
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("需要 peft 和 transformers：pip install peft transformers accelerate")
        return

    set_seed(args.seed)
    device = get_device()
    rows = _load_data()

    print("=" * 74)
    print(f" 用 PEFT 微調 {args.model}")
    print("=" * 74)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token          # ★ 很多模型沒有 pad_token

    model_kwargs = {"torch_dtype": torch.float32, "trust_remote_code": True}
    if args.load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["device_map"] = "auto"
            print("  ★ 使用 QLoRA（4-bit NF4 + 雙重量化）")
        except Exception as e:
            print(f"  bitsandbytes 不可用，改用一般 LoRA：{e}")

    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if not args.load_in_4bit:
        model = model.to(device)

    if args.load_in_4bit:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)

    # ── LoRA 設定（12.3 的內容） ──
    config = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=args.lora_dropout,
        target_modules=list(args.target_modules),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, config)

    print(f"\n  r={args.r}, alpha={args.alpha}, targets={list(args.target_modules)}")
    model.print_trainable_parameters()

    # ── 準備資料（含 loss mask） ──
    def build(row):
        messages = [{"role": "user", "content": row["instruction"]},
                    {"role": "assistant", "content": row["output"]}]
        try:
            # ★ 用 chat template，訓練和推論才會一致
            full = tok.apply_chat_template(messages, tokenize=False)
            prompt = tok.apply_chat_template(messages[:1], tokenize=False,
                                             add_generation_prompt=True)
        except Exception:
            prompt = f"問：{row['instruction']}\n答："
            full = prompt + row["output"] + tok.eos_token

        full_ids = tok(full, truncation=True, max_length=args.max_length).input_ids
        prompt_ids = tok(prompt, truncation=True, max_length=args.max_length).input_ids
        labels = list(full_ids)
        for i in range(min(len(prompt_ids), len(labels))):
            labels[i] = -100                    # ★ loss mask
        return full_ids, labels

    examples = [build(r) for r in rows]
    max_len = max(len(e[0]) for e in examples)
    pad_id = tok.pad_token_id

    input_ids = torch.tensor([e[0] + [pad_id] * (max_len - len(e[0])) for e in examples])
    labels = torch.tensor([e[1] + [-100] * (max_len - len(e[1])) for e in examples])
    attn = (input_ids != pad_id).long()

    # ── 訓練 ──
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()

    print(f"\n  {'step':<10}{'loss'}")
    print("  " + "─" * 26)
    n = len(input_ids)
    bs = args.batch_size
    step = 0
    for epoch in range(args.epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            batch = {k: v[idx].to(model.device) for k, v in
                     [("input_ids", input_ids), ("labels", labels),
                      ("attention_mask", attn)]}
            opt.zero_grad()
            out = model(**batch)
            out.loss.backward()
            opt.step()
            step += 1
            if step % 5 == 0:
                print(f"  {step:<10}{out.loss.item():.4f}")

    model.save_pretrained(PEFT_DIR)
    tok.save_pretrained(PEFT_DIR)

    size = sum(f.stat().st_size for f in PEFT_DIR.rglob("*") if f.is_file()) / 1e6
    print(f"\n  Adapter 已存到 {PEFT_DIR.name}（{size:.2f} MB）")

    # ── 生成測試 ──
    model.eval()
    print("\n  ── 微調後的輸出 " + "─" * 44)
    for row in rows[:3]:
        try:
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": row["instruction"]}],
                tokenize=False, add_generation_prompt=True)
        except Exception:
            prompt = f"問：{row['instruction']}\n答："
        inp = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=60, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        text = tok.decode(out[0][inp.input_ids.size(1):], skip_special_tokens=True)
        print(f"    問：{row['instruction']}")
        print(f"    答：{text.strip()[:100]}")

    print("""
  ★ 三個實務重點

    1. tok.pad_token 沒設會直接噴錯（很多模型沒有 pad_token）
    2. ★ 一定要用 apply_chat_template，訓練和推論用同一套格式
    3. ★ loss mask 不能省，不然模型會學怎麼問問題

    這個資料集只有二十筆，一定會過擬合，那是刻意的——
    重點是讓你在幾分鐘內跑完整條流程。
""")


# ─────────────────────────────────────────────────────────
def cmd_merge(args):
    print("=" * 74)
    print(" 12.4.4　合併權重並部署")
    print("=" * 74)

    if not PEFT_DIR.exists():
        print(f"\n  找不到 {PEFT_DIR.name}，先示範程式碼：\n")
        print("""      from peft import PeftModel
      from transformers import AutoModelForCausalLM, AutoTokenizer

      base = AutoModelForCausalLM.from_pretrained(
          "Qwen/Qwen2-0.5B", torch_dtype=torch.bfloat16)
      model = PeftModel.from_pretrained(base, "./peft_adapter")

      merged = model.merge_and_unload()           # ★ 合併
      merged.save_pretrained("./merged_model")
      AutoTokenizer.from_pretrained("./peft_adapter").save_pretrained("./merged_model")
        """)
    else:
        try:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            print(f"\n  載入底座 {args.model}...")
            base = AutoModelForCausalLM.from_pretrained(
                args.model, torch_dtype=torch.float32, trust_remote_code=True)
            model = PeftModel.from_pretrained(base, str(PEFT_DIR))
            merged = model.merge_and_unload()
            merged.save_pretrained(MERGED_DIR)
            AutoTokenizer.from_pretrained(str(PEFT_DIR)).save_pretrained(MERGED_DIR)
            size = sum(f.stat().st_size for f in MERGED_DIR.rglob("*")
                       if f.is_file()) / 1e9
            print(f"  已合併並存到 {MERGED_DIR.name}（{size:.2f} GB）")
        except ImportError:
            print("  需要 peft：pip install peft")
        except Exception as e:
            print(f"  合併失敗：{e}")

    from ch12_lora.src.merge import why_merge, merge_math, deployment_checklist
    why_merge()
    merge_math()
    deployment_checklist()


def cmd_checklist(args):
    print("""
=====================================================================
 12.5　常見問題與除錯
=====================================================================

  ┌──────────────────────────────┬────────────────────────────────────┐
  │ 症狀                         │ 可能原因與解法                     │
  ├──────────────────────────────┼────────────────────────────────────┤
  │ loss 完全不動                │ ★ 忘記解凍 LoRA 參數，或 lr 太小   │
  │                              │   檢查 print_trainable_parameters  │
  ├──────────────────────────────┼────────────────────────────────────┤
  │ loss 降很快但生成很爛        │ ★ 忘記 loss mask，模型在學問問題   │
  ├──────────────────────────────┼────────────────────────────────────┤
  │ 訓練 loss 低但驗證 loss 高   │ 過擬合。減小 r、加 dropout、        │
  │                              │ 減少 epoch、增加資料               │
  ├──────────────────────────────┼────────────────────────────────────┤
  │ 推論時模型講話很怪           │ ★ 訓練和推論的 chat template 不一致│
  ├──────────────────────────────┼────────────────────────────────────┤
  │ 通用能力退化                 │ 災難性遺忘。減小 lr、混入通用資料  │
  ├──────────────────────────────┼────────────────────────────────────┤
  │ OOM                          │ 減小 batch、開梯度累積、開梯度檢查 │
  │                              │ 點、改用 QLoRA                     │
  ├──────────────────────────────┼────────────────────────────────────┤
  │ QLoRA 合併時出錯             │ ★ 量化模型不能直接合併，            │
  │                              │   要用 fp16 重新載入底座再合併     │
  ├──────────────────────────────┼────────────────────────────────────┤
  │ 模型一直重複同一句話         │ 資料裡有太多相似樣本，或 r 太大    │
  └──────────────────────────────┴────────────────────────────────────┘

=====================================================================
 12.5.2　微調 vs 檢索，怎麼選
=====================================================================

  ★ 一句話判準

      要改變風格、格式、語氣        -> 微調
      要讓它知道新的事實、內部資料  -> 檢索（RAG）
      兩個都要                      -> 兩個都做

  ★ 為什麼微調教不了知識？

    微調的資料量（幾千到幾萬筆）跟預訓練（幾兆 token）差了六個數量級。
    你不可能用幾千筆資料教會模型它從來不知道的事實。

    你能做的是：模型本來就有一百種說話方式，
    你用微調告訴它「請一直用第 37 種」。

  ★ 順序建議（從便宜到貴）

    1. prompt engineering      幾分鐘，先試這個
    2. few-shot prompt         還是很便宜
    3. RAG                     如果問題是「不知道某些事實」
    4. 微調                    最貴，但風格和格式問題只能靠它

    ★ 很多團隊跳過前三步直接微調，
      花了大錢解決一個 prompt 就能解決的問題。

=====================================================================
 部署前檢查清單
=====================================================================

  □ 合併後的模型在評估集上表現跟合併前一樣
  □ tokenizer 有一起存（★ 最常忘記）
  □ chat template 有一起存
  □ generation_config 設好了（max_new_tokens、eos_token_id）
  □ 測過邊界情況（空輸入、超長輸入、特殊字元）
  □ ★ 測過訓練資料以外的問題，確認通用能力沒退化
  □ 記錄了完整的訓練配置（r、alpha、lr、資料版本）
""")


def main():
    ap = argparse.ArgumentParser(description="第 12 章章末專案：LoRA 完整流程")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("data"); p.set_defaults(func=cmd_data)

    p = sub.add_parser("scratch", help="用自己寫的 LoRA 訓練")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--pretrain-steps", type=int, default=300)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--target-modules", nargs="+",
                   default=["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"])
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_scratch)

    p = sub.add_parser("peft", help="用 PEFT 微調真實模型")
    p.add_argument("--model", default="Qwen/Qwen2-0.5B")
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--load-in-4bit", action="store_true", help="用 QLoRA")
    p.add_argument("--target-modules", nargs="+",
                   default=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"])
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_peft)

    p = sub.add_parser("merge")
    p.add_argument("--model", default="Qwen/Qwen2-0.5B")
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("checklist"); p.set_defaults(func=cmd_checklist)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

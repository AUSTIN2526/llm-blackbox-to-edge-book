"""
第 11 章　章末專案：SFT → 獎勵模型 → DPO 完整跑一次
======================================================

做什麼
------
sft       第一階段：教模型回答的格式（含正確的 loss mask）
rm        第二階段：訓練獎勵模型，並用準確率評估
dpo       第三階段：用 DPO 對齊，監控四個關鍵指標
all       一次跑完三個階段
compare   對齊前後的輸出對照
ppo-cost  用真實數字比較 PPO 和 DPO 的成本

為什麼值得做
------------
1. 這是**完整的**對齊流程。網路上多數教學只講其中一段，你會看到全貌。
2. 用一個極小的模型 + 合成資料，在 CPU 上幾分鐘跑完，
   重點是讓你看懂流程和指標，不是拿它去做產品。
3. `dpo` 那一段會監控 chosen_reward、rejected_reward、margin、KL 四個指標，
   這正是實務上判斷「訓練有沒有出問題」的依據。

執行
----
    python ch11_alignment/project/align_pipeline.py all
    python ch11_alignment/project/align_pipeline.py dpo --beta 0.1
    python ch11_alignment/project/align_pipeline.py compare
    python ch11_alignment/project/align_pipeline.py ppo-cost
"""
import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import get_device, set_seed

HERE = Path(__file__).parent
SFT_CKPT = HERE / "sft_model.pt"
RM_CKPT = HERE / "reward_model.pt"
DPO_CKPT = HERE / "dpo_model.pt"

# ─────────────────────────────────────────────────────────
# 合成資料：一個「風格偏好」任務
#
# 場景：使用者問技術問題，我們希望模型
#   ✓ 直接給答案、講重點
#   ✗ 不要鋪陳、不要客套、不要在結尾加總結
#
# 這正好對應 11.2.2 講的 Reward Hacking 反面——
# 我們刻意訓練一個「討厭廢話」的偏好。
# ─────────────────────────────────────────────────────────
SFT_DATA = [
    ("什麼是過擬合", "模型把訓練資料的雜訊也記下來了，導致新資料表現差。"),
    ("學習率怎麼調", "從 1e-3 開始試，loss 震盪就調小，降太慢就調大。"),
    ("什麼是梯度消失", "梯度往回傳時連乘小於一的數，前面幾層收不到訊號。"),
    ("殘差連接有什麼用", "給梯度一條直達的路，讓深層網路訓練得起來。"),
    ("為什麼要用 LayerNorm", "句子長度不固定，跟自己比才可靠，不依賴 batch。"),
    ("KV Cache 在做什麼", "把算過的鍵值存起來，生成時不用重算前面的內容。"),
    ("什麼是注意力機制", "算分數、正規化、加權平均，讓模型自己決定看哪裡。"),
    ("LoRA 的原理是什麼", "凍住原權重，旁邊掛兩個低秩矩陣，只訓練那兩個。"),
    ("什麼是分詞器", "把文字切成子詞再對應到編號，讓模型能處理。"),
    ("為什麼要位置編碼", "自注意力是集合運算，本身不知道字的順序。"),
    ("什麼是 SFT", "用指令和理想回答的配對，教模型回答的格式。"),
    ("DPO 跟 PPO 差在哪", "DPO 不需要獎勵模型，也不需要生成，兩個模型就夠。"),
]

# 偏好資料：同一個問題，簡潔版 vs 廢話版
PREF_DATA = [
    ("什麼是過擬合",
     "模型把訓練資料的雜訊也記下來了，導致新資料表現差。",
     "這是一個非常好的問題！首先讓我們來理解一下這個概念。總結來說，過擬合就是擬合過頭了。希望這個回答對你有幫助！"),
    ("學習率怎麼調",
     "從 1e-3 開始試，loss 震盪就調小，降太慢就調大。",
     "關於學習率的調整，這確實是一個很重要的主題。讓我為你詳細說明一下。總之要慢慢試。希望有幫助！"),
    ("什麼是梯度消失",
     "梯度往回傳時連乘小於一的數，前面幾層收不到訊號。",
     "這個問題問得很好！梯度消失是深度學習中的經典議題。綜合以上所述，梯度會消失。希望這樣解釋清楚了！"),
    ("殘差連接有什麼用",
     "給梯度一條直達的路，讓深層網路訓練得起來。",
     "很高興你問到這個！殘差連接是一個相當重要的概念。總結一下，它很有用。希望對你有幫助！"),
    ("為什麼要用 LayerNorm",
     "句子長度不固定，跟自己比才可靠，不依賴 batch。",
     "這是個好問題。關於正規化的選擇有很多考量。總而言之，就是要用它。希望這個回答有幫助！"),
    ("KV Cache 在做什麼",
     "把算過的鍵值存起來，生成時不用重算前面的內容。",
     "很開心你對這個有興趣！讓我來詳細解釋。總結來說就是快取。希望這樣說明夠清楚！"),
    ("什麼是注意力機制",
     "算分數、正規化、加權平均，讓模型自己決定看哪裡。",
     "這是深度學習中非常核心的概念！讓我娓娓道來。總之它很重要。希望有幫助到你！"),
    ("LoRA 的原理是什麼",
     "凍住原權重，旁邊掛兩個低秩矩陣，只訓練那兩個。",
     "感謝你的提問！LoRA 是近年很紅的技術。綜上所述，它很省資源。希望這個說明有幫助！"),
    ("什麼是分詞器",
     "把文字切成子詞再對應到編號，讓模型能處理。",
     "這個問題很有深度！分詞是 NLP 的基礎。總結來說就是切字。希望回答了你的疑問！"),
    ("為什麼要位置編碼",
     "自注意力是集合運算，本身不知道字的順序。",
     "很棒的問題！位置資訊確實很關鍵。總之要加位置編碼。希望這樣解釋清楚了！"),
    ("什麼是 SFT",
     "用指令和理想回答的配對，教模型回答的格式。",
     "謝謝提問！SFT 是對齊流程的一環。總結一下就是微調。希望有幫助！"),
    ("DPO 跟 PPO 差在哪",
     "DPO 不需要獎勵模型，也不需要生成，兩個模型就夠。",
     "這是一個很棒的比較問題！讓我詳細分析一下。總而言之 DPO 比較簡單。希望這樣說明有幫助！"),
]

USER_TAG, ASSISTANT_TAG, END_TAG = "\n問：", "\n答：", "\n#"


# ─────────────────────────────────────────────────────────
# Tokenizer（字元級，夠用了）
# ─────────────────────────────────────────────────────────
class CharTokenizer:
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
        return "".join(self.itos.get(int(i), "") for i in ids
                       if int(i) != 0)


def build_tokenizer():
    all_text = "".join(
        [USER_TAG, ASSISTANT_TAG, END_TAG]
        + [q + a for q, a in SFT_DATA]
        + [q + c + r for q, c, r in PREF_DATA]
    )
    return CharTokenizer([all_text])


def format_example(q, a):
    return f"{USER_TAG}{q}{ASSISTANT_TAG}{a}{END_TAG}"


def make_batch(tok, pairs, device, max_len=120):
    """★ 這裡示範 11.2.1 的 loss mask。"""
    ids_list, labels_list = [], []
    for q, a in pairs:
        prompt = f"{USER_TAG}{q}{ASSISTANT_TAG}"
        full = format_example(q, a)
        p_ids = tok.encode(prompt)
        f_ids = tok.encode(full)[:max_len]

        labels = list(f_ids)
        for i in range(min(len(p_ids), len(labels))):
            labels[i] = -100                    # ★ prompt 不算 loss

        pad = max_len - len(f_ids)
        ids_list.append(f_ids + [0] * pad)
        labels_list.append(labels + [-100] * pad)

    return (torch.tensor(ids_list, device=device),
            torch.tensor(labels_list, device=device))


# ─────────────────────────────────────────────────────────
# 模型
# ─────────────────────────────────────────────────────────
class TinyLM(nn.Module):
    """一個很小的語言模型。用第 10 章的 Mini-LLaMA 也可以，
    這裡用更簡單的版本，讓重點回到對齊流程上。"""

    def __init__(self, vocab_size, dim=128, num_layers=2, num_heads=4, max_len=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.pos = nn.Embedding(max_len, dim)
        layer = nn.TransformerEncoderLayer(
            dim, num_heads, dim * 4, dropout=0.1,
            batch_first=True, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, num_layers)
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight        # weight tying

    def hidden(self, ids):
        n = ids.size(1)
        pos = torch.arange(n, device=ids.device)
        x = self.emb(ids) + self.pos(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(n, ids.device)
        return self.norm(self.blocks(x, mask=mask, is_causal=True))

    def forward(self, ids):
        return self.lm_head(self.hidden(ids))

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=60, temperature=0.8, top_k=10,
                 stop_id=None, max_len=128):
        self.eval()
        for _ in range(max_new_tokens):
            logits = self(ids[:, -max_len:])[:, -1] / max(temperature, 1e-6)
            if top_k:
                kth = logits.topk(min(top_k, logits.size(-1)), -1).values[..., -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(logits.softmax(-1), 1)
            ids = torch.cat([ids, nxt], dim=1)
            if stop_id is not None and nxt.item() == stop_id:
                break
        return ids


class RewardModel(nn.Module):
    """★ 就是把 lm_head 換成輸出一個數字的 value head。"""

    def __init__(self, backbone, dim):
        super().__init__()
        self.backbone = backbone
        self.value_head = nn.Linear(dim, 1, bias=False)

    def forward(self, ids):
        h = self.backbone.hidden(ids)
        scores = self.value_head(h).squeeze(-1)          # (B, n)
        # 取最後一個非 padding 位置
        last = (ids != 0).sum(1) - 1
        return scores.gather(1, last.clamp(min=0).unsqueeze(1)).squeeze(1)


# ─────────────────────────────────────────────────────────
# 階段一：SFT
# ─────────────────────────────────────────────────────────
def run_sft(args, quiet=False):
    set_seed(args.seed)
    device = get_device()
    tok = build_tokenizer()

    model = TinyLM(tok.vocab_size, args.dim, args.num_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, weight_decay=0.01)

    ids, labels = make_batch(tok, SFT_DATA, device)

    if not quiet:
        print("=" * 70)
        print(" 階段一　SFT：教模型回答的格式")
        print("=" * 70)
        n_masked = (labels == -100).sum().item()
        total = labels.numel()
        print(f"  參數量 {sum(p.numel() for p in model.parameters()):,}")
        print(f"  ★ loss mask：{n_masked}/{total} 個位置被遮掉"
              f"（prompt + padding，不算 loss）\n")
        print(f"  {'step':<10}{'loss':<14}{'perplexity'}")
        print("  " + "─" * 36)

    model.train()
    for step in range(1, args.sft_steps + 1):
        opt.zero_grad()
        logits = model(ids)
        # 錯開一格：用前面預測後面
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if not quiet and (step % max(1, args.sft_steps // 8) == 0 or step == 1):
            print(f"  {step:<10}{loss.item():<14.4f}{torch.exp(loss).item():.2f}")

    torch.save({"state": model.state_dict(), "stoi": tok.stoi,
                "dim": args.dim, "num_layers": args.num_layers}, SFT_CKPT)

    if not quiet:
        print(f"\n  模型已存到 {SFT_CKPT.name}")
        _show_samples(model, tok, device, "SFT 之後的輸出")
        print("""
  ★ 這裡示範了 11.2.1 最重要的一件事：loss mask

    labels[prompt 的位置] = -100
    F.cross_entropy(..., ignore_index=-100)

    不做這件事，模型會同時學「怎麼問問題」和「怎麼回答」，
    結果是它可能自問自答。這是 SFT 最常見也最隱蔽的 bug。
""")
    return model, tok, device


def _show_samples(model, tok, device, title, n=4):
    print(f"\n  ── {title} " + "─" * (50 - len(title)))
    stop_id = tok.stoi.get("#")
    for q, _ in SFT_DATA[:n]:
        prompt = f"{USER_TAG}{q}{ASSISTANT_TAG}"
        ids = torch.tensor([tok.encode(prompt)], device=device)
        out = model.generate(ids, max_new_tokens=50, temperature=0.6,
                             top_k=8, stop_id=stop_id)
        text = tok.decode(out[0][len(tok.encode(prompt)):]).replace("#", "")
        print(f"    問：{q}")
        print(f"    答：{text.strip()}")


def _load_sft(device):
    if not SFT_CKPT.exists():
        raise SystemExit("請先執行 sft 階段")
    ck = torch.load(SFT_CKPT, map_location=device, weights_only=False)
    tok = build_tokenizer()
    model = TinyLM(len(ck["stoi"]), ck["dim"], ck["num_layers"]).to(device)
    model.load_state_dict(ck["state"])
    return model, tok


# ─────────────────────────────────────────────────────────
# 階段二：獎勵模型
# ─────────────────────────────────────────────────────────
def run_rm(args, quiet=False):
    set_seed(args.seed)
    device = get_device()
    sft_model, tok = _load_sft(device)

    # ★ 拿 SFT 模型當底座，因為它已經懂回答的格式
    rm = RewardModel(copy.deepcopy(sft_model), args.dim).to(device)
    opt = torch.optim.AdamW(rm.parameters(), lr=args.rm_lr)

    chosen_ids, _ = make_batch(tok, [(q, c) for q, c, _ in PREF_DATA], device)
    rejected_ids, _ = make_batch(tok, [(q, r) for q, _, r in PREF_DATA], device)

    if not quiet:
        print("\n" + "=" * 70)
        print(" 階段二　獎勵模型：把人類的喜好變成數字")
        print("=" * 70)
        print(f"  偏好資料 {len(PREF_DATA)} 組（同問題，簡潔版 vs 廢話版）")
        print(f"  ★ loss = -log σ(r_chosen - r_rejected)")
        print(f"    注意公式裡沒有絕對分數，只有分數差\n")
        print(f"  {'step':<10}{'loss':<14}{'準確率':<12}{'r_chosen':<14}{'r_rejected'}")
        print("  " + "─" * 62)

    rm.train()
    for step in range(1, args.rm_steps + 1):
        opt.zero_grad()
        rc = rm(chosen_ids)
        rr = rm(rejected_ids)
        loss = -F.logsigmoid(rc - rr).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
        opt.step()

        if not quiet and (step % max(1, args.rm_steps // 8) == 0 or step == 1):
            acc = (rc > rr).float().mean().item()
            print(f"  {step:<10}{loss.item():<14.4f}{acc:<12.1%}"
                  f"{rc.mean().item():<14.3f}{rr.mean().item():.3f}")

    torch.save({"state": rm.state_dict(), "dim": args.dim,
                "num_layers": args.num_layers}, RM_CKPT)

    if not quiet:
        with torch.no_grad():
            rc, rr = rm(chosen_ids), rm(rejected_ids)
        print(f"\n  最終準確率 {(rc > rr).float().mean().item():.1%}")
        print(f"  模型已存到 {RM_CKPT.name}")
        print("""
  ★ 三個要記住的重點

    1. 獎勵模型的分數是**相對的**。
       整體加減一個常數完全不影響結果，看到 r=3.2 不代表什麼。

    2. 評估指標是準確率（r_chosen > r_rejected 的比例）。
       實務上好的獎勵模型大約 70~75%。
       為什麼不是 95%？因為人類自己的一致性也只有 70~80%，
       獎勵模型不可能比它學的訊號更準。

    3. ★ 這個模型會被 Reward Hack。
       我們訓練它「討厭廢話」，但如果用 PPO 猛烈優化，
       模型可能學會其他奇怪的捷徑。這就是為什麼要有 KL 懲罰。
""")
    return rm


# ─────────────────────────────────────────────────────────
# 階段三：DPO
# ─────────────────────────────────────────────────────────
def batch_logps(model, ids, labels):
    """算「整段回答的 log 機率總和」（只算回答部分）。"""
    logits = model(ids)[:, :-1]
    lbl = labels[:, 1:].clone()
    mask = lbl != -100
    lbl[~mask] = 0
    per_token = torch.gather(logits.log_softmax(-1), 2, lbl.unsqueeze(2)).squeeze(2)
    return (per_token * mask).sum(-1)


def run_dpo(args, quiet=False):
    set_seed(args.seed)
    device = get_device()

    policy, tok = _load_sft(device)
    ref = copy.deepcopy(policy).eval()
    for p in ref.parameters():
        p.requires_grad = False              # ★ reference model 完全凍住

    opt = torch.optim.AdamW(policy.parameters(), lr=args.dpo_lr)

    c_ids, c_labels = make_batch(tok, [(q, c) for q, c, _ in PREF_DATA], device)
    r_ids, r_labels = make_batch(tok, [(q, r) for q, _, r in PREF_DATA], device)

    # ref 的 log 機率只要算一次
    with torch.no_grad():
        ref_c = batch_logps(ref, c_ids, c_labels)
        ref_r = batch_logps(ref, r_ids, r_labels)

    if not quiet:
        print("\n" + "=" * 70)
        print(" 階段三　DPO：不用獎勵模型，直接對齊")
        print("=" * 70)
        print(f"  β = {args.beta}")
        print(f"  ★ 只有兩個模型：policy（訓練）和 ref（凍住）")
        print(f"    對照 PPO 要四個模型\n")
        print(f"  {'step':<8}{'loss':<12}{'margin':<12}{'r_chosen':<12}"
              f"{'r_rejected':<14}{'KL(約)':<10}{'準確率'}")
        print("  " + "─" * 78)

    history = []
    policy.train()
    for step in range(1, args.dpo_steps + 1):
        opt.zero_grad()
        pi_c = batch_logps(policy, c_ids, c_labels)
        pi_r = batch_logps(policy, r_ids, r_labels)

        logits = args.beta * ((pi_c - pi_r) - (ref_c - ref_r))
        loss = -F.logsigmoid(logits).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            cr = args.beta * (pi_c - ref_c)
            rj = args.beta * (pi_r - ref_r)
            margin = (cr - rj).mean().item()
            acc = (logits > 0).float().mean().item()
            kl = ((pi_c - ref_c).abs() + (pi_r - ref_r).abs()).mean().item() / 2
        history.append((loss.item(), margin, cr.mean().item(), rj.mean().item(), kl))

        if not quiet and (step % max(1, args.dpo_steps // 10) == 0 or step == 1):
            print(f"  {step:<8}{loss.item():<12.4f}{margin:<12.4f}"
                  f"{cr.mean().item():<12.4f}{rj.mean().item():<14.4f}"
                  f"{kl:<10.2f}{acc:.1%}")

    torch.save({"state": policy.state_dict(), "stoi": tok.stoi,
                "dim": args.dim, "num_layers": args.num_layers}, DPO_CKPT)

    if not quiet:
        print(f"\n  模型已存到 {DPO_CKPT.name}")
        _show_samples(policy, tok, device, "DPO 之後的輸出")
        _diagnose(history)
    return policy, tok, device


def _diagnose(history):
    """★ 用四個指標診斷訓練狀況。這是實務上最實用的一段。"""
    first, last = history[0], history[-1]
    loss_d = last[0] - first[0]
    margin_d = last[1] - first[1]
    chosen_d = last[2] - first[2]
    kl_d = last[4] - first[4]

    print("\n  ── 訓練診斷 " + "─" * 48)
    print(f"  {'指標':<20}{'起點':<14}{'終點':<14}{'變化':<14}{'判讀'}")
    print("  " + "─" * 76)

    print(f"  {'loss':<20}{first[0]:<14.4f}{last[0]:<14.4f}{loss_d:<+14.4f}"
          f"{'正常下降' if loss_d < -0.05 else '★ 沒在學'}")
    print(f"  {'reward margin':<20}{first[1]:<14.4f}{last[1]:<14.4f}{margin_d:<+14.4f}"
          f"{'正常上升' if margin_d > 0 else '★ 沒有分開'}")
    print(f"  {'chosen_reward':<20}{first[2]:<14.4f}{last[2]:<14.4f}{chosen_d:<+14.4f}"
          f"{'健康' if chosen_d >= -0.02 else '★ 模型整體退化中'}")
    print(f"  {'KL(policy‖ref)':<20}{first[4]:<14.2f}{last[4]:<14.2f}{kl_d:<+14.2f}"
          f"{'合理' if kl_d < 30 else '★ 跑太遠了，調大 β'}")

    print("""
  ★ 這四個指標就是實務上判斷 DPO 有沒有出問題的依據

    1. loss             應該從 0.693 穩定下降
    2. reward margin    chosen 和 rejected 應該越拉越開
    3. chosen_reward    ★ 如果它在下降，代表 DPO 的已知問題出現了：
                          模型透過「一起壓低兩邊」來降低 loss，
                          結果連好答案的機率也被拖下去。
                          解法：加一項 SFT loss，或降低學習率。
    4. KL               應該緩慢上升，飆升代表模型跑掉了
""")


# ─────────────────────────────────────────────────────────
# 對照
# ─────────────────────────────────────────────────────────
def compare(args):
    device = get_device()
    if not (SFT_CKPT.exists() and DPO_CKPT.exists()):
        raise SystemExit("請先執行：python align_pipeline.py all")

    sft_model, tok = _load_sft(device)
    ck = torch.load(DPO_CKPT, map_location=device, weights_only=False)
    dpo_model = TinyLM(len(ck["stoi"]), ck["dim"], ck["num_layers"]).to(device)
    dpo_model.load_state_dict(ck["state"])

    stop_id = tok.stoi.get("#")
    print("=" * 78)
    print(" 對齊前後對照")
    print("=" * 78)

    set_seed(0)
    lens_sft, lens_dpo = [], []
    for q, _, _ in PREF_DATA[:6]:
        prompt = f"{USER_TAG}{q}{ASSISTANT_TAG}"
        ids = torch.tensor([tok.encode(prompt)], device=device)
        plen = len(tok.encode(prompt))

        set_seed(0)
        a1 = tok.decode(sft_model.generate(ids, 50, 0.6, 8, stop_id)[0][plen:])
        set_seed(0)
        a2 = tok.decode(dpo_model.generate(ids, 50, 0.6, 8, stop_id)[0][plen:])
        a1, a2 = a1.replace("#", "").strip(), a2.replace("#", "").strip()
        lens_sft.append(len(a1))
        lens_dpo.append(len(a2))

        print(f"\n  問：{q}")
        print(f"    SFT  ：{a1}")
        print(f"    DPO  ：{a2}")

    print(f"""

  ── 量化比較 ──────────────────────────────────────
    SFT 平均回答長度  {sum(lens_sft)/len(lens_sft):.1f} 字
    DPO 平均回答長度  {sum(lens_dpo)/len(lens_dpo):.1f} 字

  ★ 這個模型太小、資料太少，差異可能不明顯，那是預期的。

    重點是流程和指標，不是這個玩具模型的輸出品質。
    真實的對齊要在幾十億參數的模型上、用幾萬筆偏好資料才看得出效果。

  ★ 但「回答長度」這個指標本身很重要。
    實務上做完 RLHF，第一件要檢查的事就是回答長度有沒有暴增——
    那是 Reward Hacking 最常見的症狀（11.2.2 講過）。
""")


def ppo_cost(args):
    """用真實數字比較 PPO 和 DPO 的成本。"""
    print("=" * 74)
    print(" PPO vs DPO 成本比較")
    print("=" * 74)
    print("""
  記憶體估算（fp16，全參數訓練）
    推論       每 1B 參數約 2 GB
    訓練       每 1B 參數約 16 GB（權重 + 梯度 + Adam 兩個狀態）
""")
    print(f"  {'模型':<12}{'PPO 記憶體':<20}{'DPO 記憶體':<20}{'省下'}")
    print("  " + "─" * 62)
    for name, b in [("1B", 1), ("7B", 7), ("13B", 13), ("70B", 70)]:
        ppo = b * (16 + 16 + 2 + 2)      # policy訓 + value訓 + ref凍 + rm凍
        dpo = b * (16 + 2)               # policy訓 + ref凍
        print(f"  {name:<12}{f'{ppo} GB':<20}{f'{dpo} GB':<20}{ppo-dpo} GB "
              f"({1-dpo/ppo:.0%})")

    print("""
  ┌──────────────────┬────────────────────────┬───────────────────────┐
  │                  │ PPO                    │ DPO                   │
  ├──────────────────┼────────────────────────┼───────────────────────┤
  │ 模型數           │ ★ 4（2 個要訓練）      │ ★ 2（1 個要訓練）     │
  │ 要先訓練 RM 嗎   │ ★ 要                   │ 不用                  │
  │ 要生成嗎         │ ★ 要（最慢的一步）     │ 不用                  │
  │ 主要超參數       │ 10+ 個                 │ 主要就 β              │
  │ 訓練穩定性       │ 難調                   │ 穩定                  │
  │ 核心程式碼       │ 二十幾行 + 一堆輔助    │ ★ 六行                │
  │ 效果上限         │ 較高                   │ 稍低                  │
  │ 資料             │ 可 online 採樣         │ ★ 只能離線            │
  └──────────────────┴────────────────────────┴───────────────────────┘

  ★ 加上第 12 章的 LoRA，DPO 的記憶體還能再砍一個量級。
    7B 模型 + LoRA + DPO，一張 24GB 的卡就跑得動。

    這就是為什麼「個人開發者也能做對齊」在 2024 年變成現實。
""")


def run_all(args):
    run_sft(args)
    run_rm(args)
    run_dpo(args)
    print("\n" + "=" * 70)
    print(" 三個階段跑完了")
    print("=" * 70)
    print("""
  你剛剛完整走過了 11.1 那張表：

    階段一 SFT   -> 教模型「回答的格式」（含 loss mask）
    階段二 RM    -> 把「人類的比較」變成數字（Bradley-Terry loss）
    階段三 DPO   -> 直接用偏好資料對齊（不需要 RM，不需要生成）

  ★ 注意一件很有趣的事：
    我們訓練了獎勵模型，但 DPO 根本沒用到它。

    這正是 11.4 的核心洞察——
    獎勵模型可以「用策略本身表示出來」，所以它可以不用存在。

    那為什麼還要訓練它？因為它是很好的「評估工具」：
    你可以用它來自動評分對齊前後的輸出。

  接下來試試：
    python align_pipeline.py compare     # 對齊前後對照
    python align_pipeline.py ppo-cost    # 成本比較
""")


def main():
    ap = argparse.ArgumentParser(description="第 11 章章末專案：完整對齊流程")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--dim", type=int, default=128)
        p.add_argument("--num-layers", type=int, default=2)
        p.add_argument("--sft-steps", type=int, default=400)
        p.add_argument("--rm-steps", type=int, default=200)
        p.add_argument("--dpo-steps", type=int, default=200)
        p.add_argument("--sft-lr", type=float, default=3e-3)
        p.add_argument("--rm-lr", type=float, default=1e-3)
        p.add_argument("--dpo-lr", type=float, default=5e-5)
        p.add_argument("--beta", type=float, default=0.1)
        p.add_argument("--seed", type=int, default=42)

    for name, fn in [("sft", run_sft), ("rm", run_rm),
                     ("dpo", run_dpo), ("all", run_all)]:
        p = sub.add_parser(name)
        add_common(p)
        p.set_defaults(func=fn)

    p = sub.add_parser("compare"); add_common(p); p.set_defaults(func=compare)
    p = sub.add_parser("ppo-cost"); p.set_defaults(func=ppo_cost)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

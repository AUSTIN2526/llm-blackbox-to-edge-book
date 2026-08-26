"""
12.2.4　把 LoRA 注入任意模型（不用 PEFT）

看懂這支程式，你就知道 PEFT 的 get_peft_model() 到底做了什麼。

執行：
    python -m ch12_lora.src.inject
"""
import torch
import torch.nn as nn

from .lora_scratch import LoRALinear


def find_target_modules(model, target_names):
    """找出所有名字符合的 nn.Linear。

    target_names 例如 ["q_proj", "v_proj"]。
    比對方式是「名字結尾符合」，這跟 PEFT 的行為一致。
    """
    found = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if any(name.endswith(t) or name.split(".")[-1] == t for t in target_names):
                found.append((name, module))
    return found


def inject_lora(model, target_names=("q_proj", "v_proj"), r=8, alpha=16,
                dropout=0.0, verbose=True):
    """把模型裡符合條件的 nn.Linear 換成 LoRALinear。

    ★ 這就是 PEFT 的 get_peft_model() 在做的事，只是它處理了更多邊界情況。
    """
    targets = find_target_modules(model, target_names)

    if verbose:
        print(f"  找到 {len(targets)} 個目標模組")

    for name, module in targets:
        # 找到它的父模組，然後把它替換掉
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        child_name = name.rsplit(".", 1)[-1]
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, LoRALinear(module, r, alpha, dropout))

    # 把其他所有參數凍住
    for name, param in model.named_parameters():
        if "lora_" not in name:
            param.requires_grad = False

    if verbose:
        report_trainable(model)
    return model


def report_trainable(model, title="LoRA 注入結果"):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n  ── {title} " + "─" * max(0, 46 - len(title)))
    print(f"    總參數量　　{total:>16,}")
    print(f"    可訓練參數　{trainable:>16,}  ({trainable/total:.4%})")
    print(f"    凍結參數　　{total - trainable:>16,}")
    return {"total": total, "trainable": trainable, "ratio": trainable / total}


def save_lora_only(model, path):
    """★ 只存 LoRA 權重。這是 LoRA 另一個很實用的優點。

    一個 7B 模型的完整權重是 14 GB，
    LoRA adapter 通常只有幾十 MB。

    你可以為不同任務訓練不同的 adapter，全部存起來，
    推論時根據需要載入不同的 adapter，底座模型只要一份。
    """
    state = {k: v for k, v in model.state_dict().items() if "lora_" in k}
    torch.save(state, path)
    size_mb = sum(v.numel() * v.element_size() for v in state.values()) / 1e6
    print(f"  只存 LoRA 權重：{len(state)} 個張量，約 {size_mb:.2f} MB")
    return state


def load_lora_only(model, path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"  載入 {len(state)} 個 LoRA 張量")
    return model


def merge_all(model):
    """把模型裡所有的 LoRALinear 合併。"""
    n = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()
            n += 1
    print(f"  已合併 {n} 個 LoRA 層")
    return model


def demo():
    """用一個小的 Transformer 示範完整流程。"""
    torch.manual_seed(0)

    class TinyAttention(nn.Module):
        def __init__(self, d=64):
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x):
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
            attn = (q @ k.transpose(-2, -1) / 8.0).softmax(-1)
            return self.o_proj(attn @ v)

    class TinyMLP(nn.Module):
        def __init__(self, d=64):
            super().__init__()
            self.gate_proj = nn.Linear(d, d * 4, bias=False)
            self.up_proj = nn.Linear(d, d * 4, bias=False)
            self.down_proj = nn.Linear(d * 4, d, bias=False)

        def forward(self, x):
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x))
                                  * self.up_proj(x))

    class TinyBlock(nn.Module):
        def __init__(self, d=64):
            super().__init__()
            self.self_attn = TinyAttention(d)
            self.mlp = TinyMLP(d)
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)

        def forward(self, x):
            x = x + self.self_attn(self.n1(x))
            return x + self.mlp(self.n2(x))

    class TinyModel(nn.Module):
        def __init__(self, vocab=100, d=64, layers=4):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList([TinyBlock(d) for _ in range(layers)])
            self.head = nn.Linear(d, vocab, bias=False)

        def forward(self, ids):
            x = self.emb(ids)
            for l in self.layers:
                x = l(x)
            return self.head(x)

    print("  ── 情境一：論文的原始設定（只掛 q_proj 和 v_proj）")
    model = TinyModel()
    inject_lora(model, ("q_proj", "v_proj"), r=8, alpha=16)

    print("\n  ── 情境二：現在的推薦做法（含 FFN）")
    model2 = TinyModel()
    inject_lora(model2, ("q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj"), r=8, alpha=16)

    print("\n  ── 驗證：注入後輸出跟原本一樣（因為 B=0）")
    torch.manual_seed(0)
    orig = TinyModel()
    torch.manual_seed(0)
    injected = inject_lora(TinyModel(), ("q_proj", "v_proj"), verbose=False)
    ids = torch.randint(0, 100, (2, 10))
    with torch.no_grad():
        print(f"    最大差距 {(orig(ids) - injected(ids)).abs().max():.2e}")

    print("""
  ── 這支程式做了什麼 ────────────────────────────────
    1. 走遍模型的所有模組，找出名字符合的 nn.Linear
    2. 把它們替換成 LoRALinear（原層變成 base，凍住）
    3. 把所有非 LoRA 參數的 requires_grad 設成 False

  ★ PEFT 的 get_peft_model() 做的就是這三件事，
    只是它多處理了量化層、多個 adapter、儲存格式等等細節。

    但核心邏輯就是上面這三步。
""")


if __name__ == "__main__":
    demo()

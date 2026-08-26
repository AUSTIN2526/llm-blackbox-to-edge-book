"""
把 10.2 ~ 10.5 的零件全部組起來，蓋一個 Mini-LLaMA。

跟第 7 章的 Transformer 比較：
  LayerNorm    -> RMSNorm
  GELU FFN     -> SwiGLU
  學習式位置編碼 -> RoPE
  MHA          -> GQA
  Post-LN      -> Pre-LN
  有 bias      -> 全部拿掉 bias
"""
import torch
import torch.nn as nn

from .gqa import GroupedQueryAttention
from .moe import MoELayer
from .rmsnorm import RMSNorm
from .swiglu import SwiGLU


class MiniLlamaBlock(nn.Module):
    """一個 Decoder Block。

    結構（Pre-LN）：
        h = x + Attention(RMSNorm(x))
        out = h + FFN(RMSNorm(h))

    跟第 7 章的 EncoderBlock 形狀完全一樣，只是零件全換了。
    """

    def __init__(self, dim, num_heads, num_kv_heads=None, max_seq_len=2048,
                 use_moe=False, num_experts=8, top_k=2, rope_base=10000.0):
        super().__init__()
        self.attn = GroupedQueryAttention(dim, num_heads, num_kv_heads,
                                          max_seq_len, rope_base)
        self.attn_norm = RMSNorm(dim)
        self.ffn_norm = RMSNorm(dim)
        self.use_moe = use_moe
        self.ffn = (MoELayer(dim, num_experts, top_k) if use_moe else SwiGLU(dim))

    def forward(self, x, mask=None, past_kv=None, use_cache=False):
        h, present = self.attn(self.attn_norm(x), mask, past_kv, use_cache)
        x = x + h                                   # 殘差（第四次出現的那個加號）

        ffn_out = self.ffn(self.ffn_norm(x))
        if self.use_moe and isinstance(ffn_out, tuple):
            ffn_out = ffn_out[0]
        x = x + ffn_out
        return x, present


class MiniLlama(nn.Module):
    """一個可以真的訓練起來的迷你 LLaMA。

    跟真的 LLaMA 的差別只有規模。架構是一樣的。
    """

    def __init__(self, vocab_size, dim=256, num_layers=4, num_heads=8,
                 num_kv_heads=2, max_seq_len=512, use_moe=False,
                 num_experts=8, top_k=2, tie_weights=True, rope_base=10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len

        # ★ 注意：沒有位置編碼的 Embedding。位置資訊由 RoPE 在 Attention 裡加
        self.tok_emb = nn.Embedding(vocab_size, dim)

        self.layers = nn.ModuleList([
            MiniLlamaBlock(dim, num_heads, num_kv_heads, max_seq_len,
                           use_moe, num_experts, top_k, rope_base)
            for _ in range(num_layers)
        ])
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _causal_mask(self, n, device, offset=0):
        total = offset + n
        m = torch.tril(torch.ones(total, total, dtype=torch.bool, device=device))
        return m[offset:total, :total].unsqueeze(0).unsqueeze(0)

    def forward(self, ids, past_kvs=None, use_cache=False):
        B, n = ids.shape
        offset = past_kvs[0][0].size(2) if past_kvs else 0

        x = self.tok_emb(ids)
        mask = self._causal_mask(n, ids.device, offset)

        presents = []
        for i, layer in enumerate(self.layers):
            past = past_kvs[i] if past_kvs else None
            x, present = layer(x, mask, past, use_cache)
            presents.append(present)

        logits = self.lm_head(self.norm(x))
        return (logits, presents) if use_cache else logits

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=50, temperature=1.0, top_k=0,
                 eos_id=None):
        """帶 KV Cache 的生成（第 8.4.4、8.4.5 的內容）。"""
        self.eval()
        past = None
        for _ in range(max_new_tokens):
            inp = ids[:, -1:] if past else ids
            logits, past = self(inp, past_kvs=past, use_cache=True)
            logits = logits[:, -1] / max(temperature, 1e-6)

            if top_k:
                kth = logits.topk(min(top_k, logits.size(-1)), -1).values[..., -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))

            nxt = (torch.multinomial(logits.softmax(-1), 1) if temperature > 0
                   else logits.argmax(-1, keepdim=True))
            ids = torch.cat([ids, nxt], dim=1)

            if eos_id is not None and nxt.item() == eos_id:
                break
        return ids


def compare_with_ch7():
    """跟第 7 章的 Transformer 對照。"""
    print(f"  {'零件':<24}{'第 7 章（2017）':<28}{'Mini-LLaMA（2024）'}")
    print("  " + "─" * 76)
    rows = [
        ("正規化", "LayerNorm（減平均 + β）", "RMSNorm（只縮放）"),
        ("LN 位置", "Post-LN", "Pre-LN"),
        ("FFN", "Linear-GELU-Linear", "SwiGLU（三個矩陣、有閘門）"),
        ("位置編碼", "正弦 / 學習式，加在輸入", "RoPE，在 Attention 裡旋轉"),
        ("注意力", "MHA（每頭一組 KV）", "GQA（多頭共用 KV）"),
        ("bias", "有", "全部拿掉"),
        ("輸出層", "獨立的 Linear", "跟 Embedding 共用權重"),
    ]
    for r in rows:
        print(f"  {r[0]:<24}{r[1]:<28}{r[2]}")

    print("""
  ★ 注意：這七項沒有一項改變了 Transformer 的核心思想。
    Attention + FFN + 殘差，這個骨架七年沒變。

    改的全部是「零件」——為了更好訓練、更省記憶體、更快。

    這就是 10.1 那句話的意思：七年之間，架構沒有革命，只有零件替換。
""")


if __name__ == "__main__":
    torch.manual_seed(0)
    model = MiniLlama(vocab_size=1000, dim=256, num_layers=4,
                      num_heads=8, num_kv_heads=2)

    ids = torch.randint(0, 1000, (2, 16))
    logits = model(ids)

    print(f"輸入   {tuple(ids.shape)}")
    print(f"輸出   {tuple(logits.shape)}")
    print(f"參數量 {sum(p.numel() for p in model.parameters()):,}")
    print(f"生成   {tuple(model.generate(ids[:1, :4], max_new_tokens=10).shape)}\n")

    compare_with_ch7()

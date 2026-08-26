"""
10.5　MoE，把模型變大但不變慢

執行：
    python -m ch10_modern_llm.src.moe
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .swiglu import SwiGLU


class MoELayer(nn.Module):
    """稀疏混合專家層。

    ★ 核心想法：
      不要只有一個 FFN，開很多個（專家）。
      每個 token 只送去其中幾個專家，其他專家完全不參與計算。

      結果就是：總參數量變很大，但每個 token 的計算量不變。

    ★ 為什麼有效？
      直覺上，不同的專家會分化去處理不同類型的內容
      （有的擅長程式碼、有的擅長中文、有的擅長數學）。
      這比讓一個 FFN 什麼都要會來得容易。

    ★ 代價：
      1. 記憶體要放得下全部專家（雖然不算，還是要載入）
      2. 負載不平衡：如果所有 token 都擠到同一個專家，其他專家就白養了
      3. 分散式訓練時的通訊成本很高
    """

    def __init__(self, dim, num_experts=8, top_k=2, expert_hidden=None,
                 capacity_factor=1.25):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor

        # 路由器：決定每個 token 該去哪幾個專家
        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList([
            SwiGLU(dim, expert_hidden) for _ in range(num_experts)
        ])

    def forward(self, x, return_aux=False):
        """
        x: (B, n, d)
        """
        B, n, d = x.shape
        x_flat = x.view(-1, d)                       # (B*n, d)

        # 1. 路由：算每個 token 對每個專家的分數
        router_logits = self.gate(x_flat)            # (B*n, E)
        router_probs = router_logits.softmax(-1)

        # 2. 選 top-k 個專家
        topk_probs, topk_idx = router_probs.topk(self.top_k, dim=-1)
        topk_probs = topk_probs / topk_probs.sum(-1, keepdim=True)   # 重新正規化

        # 3. 只跑被選中的專家
        out = torch.zeros_like(x_flat)
        for e in range(self.num_experts):
            # 找出這一輪送到專家 e 的所有 token
            mask = (topk_idx == e)
            if not mask.any():
                continue
            token_idx, slot = mask.nonzero(as_tuple=True)
            weight = topk_probs[token_idx, slot].unsqueeze(-1)
            out[token_idx] += weight * self.experts[e](x_flat[token_idx])

        out = out.view(B, n, d)

        if not return_aux:
            return out

        # 4. 負載平衡損失（auxiliary loss）
        #    ★ 沒有這一項，路由器會偷懶把所有 token 都送到同幾個專家
        #      （因為那幾個訓練得比較好，形成正回饋），其他專家就白養了。
        #    公式：E × Σ(每個專家分到的 token 比例 × 平均路由機率)
        with torch.no_grad():
            expert_mask = F.one_hot(topk_idx, self.num_experts).sum(1).float()
            fraction = expert_mask.mean(0)                   # 每個專家分到多少比例
        prob_mean = router_probs.mean(0)
        aux_loss = self.num_experts * (fraction * prob_mean).sum()

        return out, aux_loss, fraction


def why_moe():
    print("""
  10.5　MoE，把模型變大但不變慢

  問題
  ────
  Scaling Law 說參數越多效果越好。但參數越多，推論也越慢越貴。
  有沒有辦法「參數變多但計算量不變」？

  MoE 的答案
  ──────────
    把一個大 FFN 換成 N 個小 FFN（專家）+ 一個路由器。
    每個 token 只送去 top-k 個專家（通常 k=2）。

    總參數：N 倍
    每個 token 的計算量：k/N 倍 -> 幾乎沒變

  ★ 一個很好記的比喻
    原本是一個什麼都要會的全科醫生。
    現在是一整棟醫院，門口有掛號櫃台（路由器），
    每個病人只看兩位專科醫師。
    醫院變大了，但每個病人的看診時間沒變。
""")


def demo():
    torch.manual_seed(0)
    dim, n_experts, top_k = 256, 8, 2

    moe = MoELayer(dim, n_experts, top_k)
    dense = SwiGLU(dim)

    moe_params = sum(p.numel() for p in moe.parameters())
    dense_params = sum(p.numel() for p in dense.parameters())

    print(f"  設定：dim={dim}, 專家數={n_experts}, top_k={top_k}\n")
    print(f"  {'類型':<24}{'總參數':<18}{'每 token 實際用到'}")
    print("  " + "─" * 62)
    print(f"  {'密集 FFN (SwiGLU)':<24}{dense_params:<18,}{dense_params:,}")
    active = dense_params * top_k + moe.gate.weight.numel()
    print(f"  {f'MoE ({n_experts} 專家, top-{top_k})':<24}{moe_params:<18,}{active:,}")
    print(f"\n  總參數變成 {moe_params/dense_params:.1f} 倍，"
          f"但每個 token 只用到 {active/moe_params:.1%}")

    # 跑一次看路由分布
    x = torch.randn(4, 32, dim)
    out, aux, fraction = moe(x, return_aux=True)

    print(f"\n  輸入 {tuple(x.shape)} -> 輸出 {tuple(out.shape)}")
    print(f"  負載平衡損失 {aux.item():.4f}（理想值接近 1.0）\n")
    print(f"  {'專家':<10}{'分到的 token 比例':<22}{'分布'}")
    print("  " + "─" * 56)
    for e, f in enumerate(fraction.tolist()):
        bar = "█" * int(f * 100)
        print(f"  {e:<10}{f:<22.4f}{bar}")

    print("""
  ★ 負載平衡是 MoE 最麻煩的工程問題。

    沒有 aux_loss 的話，路由器會形成正回饋：
    某個專家一開始被選得多 -> 訓練得比較好 -> 更容易被選 -> 其他專家餓死。

    aux_loss 會懲罰「分布太不平均」的路由，逼它把 token 分散出去。
""")


def real_models():
    print(f"  {'模型':<28}{'總參數':<14}{'啟用參數':<14}{'專家數':<10}{'top-k'}")
    print("  " + "─" * 74)
    rows = [
        ("Mixtral 8x7B", "46.7B", "12.9B", "8", "2"),
        ("Mixtral 8x22B", "141B", "39B", "8", "2"),
        ("DeepSeek-V2", "236B", "21B", "160+2", "6"),
        ("Qwen2-57B-A14B", "57B", "14B", "64", "8"),
    ]
    for r in rows:
        print(f"  {r[0]:<28}{r[1]:<14}{r[2]:<14}{r[3]:<10}{r[4]}")

    print("""
  ★ 注意 Mixtral 8x7B 的名字容易誤導：
    它不是 8 × 7B = 56B，而是 46.7B。
    因為只有 FFN 那部分被複製成 8 份，Attention 和 Embedding 是共用的。

  ★ 實務上的取捨
    優點  同樣的推論成本，效果接近大好幾倍的密集模型
    缺點  1. 記憶體還是要放得下全部參數（載入時全部要進 VRAM）
          2. 分散式訓練的通訊成本很高
          3. 微調比較困難（第 12 章的 LoRA 在 MoE 上要特別處理）

    所以 MoE 適合「有很多卡但想省推論成本」的場景，
    不適合個人開發者在單卡上玩。
""")


def main():
    why_moe()
    print("─" * 4 + " 實際跑一次 " + "─" * 48)
    demo()
    print("─" * 4 + " 真實的 MoE 模型 " + "─" * 44)
    real_models()


if __name__ == "__main__":
    main()

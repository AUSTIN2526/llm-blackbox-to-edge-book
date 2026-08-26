"""
11.4　DPO：把強化學習整個拿掉

執行：
    python -m ch11_alignment.src.dpo
"""
import torch
import torch.nn.functional as F


def the_insight():
    print("""
  11.4　DPO 的核心洞察

  RLHF 的流程長這樣：

      偏好資料 -> 訓練獎勵模型 -> 用 PPO 優化 policy

  DPO 的作者問了一個問題：

      ★ 中間那個獎勵模型，非得存在不可嗎？

  數學上的推導（結論版）
  ──────────────────────
  在「最大化獎勵，同時被 KL 拉住」這個目標下，最佳策略有解析解：

      π*(y|x) = (1/Z(x)) · π_ref(y|x) · exp(r(x,y) / β)

  把它反解出獎勵函數：

      r(x,y) = β · log[ π*(y|x) / π_ref(y|x) ] + β·log Z(x)

  ★ 這一步是全部的關鍵：
    獎勵函數可以「用策略本身表示出來」。

  然後把這個表達式代回 Bradley-Terry loss（11.2.2 那條）。
  那個討厭的 log Z(x)（配分函數，算不出來的東西）
  在相減時剛好抵消掉，因為 chosen 和 rejected 用的是同一個 prompt。

  最後得到 DPO 的損失函數：

      L = -log σ( β·log[π(y_w|x)/π_ref(y_w|x)]
                - β·log[π(y_l|x)/π_ref(y_l|x)] )

  ★ 看懂這條式子的形狀

    它跟 11.2.2 的 Bradley-Terry loss 長得一模一樣：
        -log σ(好的分數 - 壞的分數)

    只是「分數」的定義從「獎勵模型的輸出」
    換成了「policy 相對於 ref 的 log 機率比」。

    所以你可以說：★ DPO 讓語言模型自己當自己的獎勵模型。
""")


def dpo_loss(policy_chosen_logps, policy_rejected_logps,
             ref_chosen_logps, ref_rejected_logps, beta=0.1,
             label_smoothing=0.0):
    """DPO 的損失函數。整段程式碼比 PPO 的一個階段還短。

    參數都是「整段回答的 log 機率總和」。
    """
    # 兩條 log ratio
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps

    logits = beta * (pi_logratios - ref_logratios)

    if label_smoothing > 0:
        # cDPO：假設偏好標註有一定比例是錯的，避免模型過度自信
        loss = (-F.logsigmoid(logits) * (1 - label_smoothing)
                - F.logsigmoid(-logits) * label_smoothing)
    else:
        loss = -F.logsigmoid(logits)

    # 這兩個是監控用的指標，訓練時很有用
    chosen_reward = beta * (policy_chosen_logps - ref_chosen_logps).detach()
    rejected_reward = beta * (policy_rejected_logps - ref_rejected_logps).detach()

    return loss.mean(), chosen_reward, rejected_reward


def get_batch_logps(logits, labels, ignore_index=-100):
    """算「整段回答的 log 機率總和」。

    ★ 這裡有兩個很容易出錯的地方：
      1. logits 和 labels 要錯開一格（預測下一個 token）
      2. prompt 的部分要排除掉（跟 SFT 的 loss mask 一樣的道理）
    """
    logits = logits[:, :-1]           # 去掉最後一個
    labels = labels[:, 1:].clone()    # 去掉第一個

    mask = labels != ignore_index
    labels[~mask] = 0                 # gather 不吃 -100，先換掉

    per_token_logps = torch.gather(
        logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)
    ).squeeze(2)

    return (per_token_logps * mask).sum(-1)      # 只加真實回答的部分


def manual_demo():
    """手算 DPO loss，看它怎麼運作。"""
    print("""
  用具體數字看 DPO loss 怎麼動。

  假設 β=0.1，四個 log 機率如下（都是負數，因為是 log 機率）：
""")
    beta = 0.1
    cases = [
        # (pi_c, pi_r, ref_c, ref_r, 說明)
        (-10.0, -10.0, -10.0, -10.0, "policy 跟 ref 一樣（訓練起點）"),
        (-8.0, -12.0, -10.0, -10.0, "★ policy 學會偏好 chosen 了"),
        (-12.0, -8.0, -10.0, -10.0, "★ policy 學反了"),
        (-5.0, -15.0, -10.0, -10.0, "policy 非常偏好 chosen"),
        (-8.0, -12.0, -8.0, -12.0, "ref 本來就偏好 chosen，policy 沒進步"),
    ]

    print(f"  {'π(chosen)':<12}{'π(rej)':<10}{'ref(c)':<10}{'ref(r)':<10}"
          f"{'loss':<12}{'隱含獎勵差':<14}{'說明'}")
    print("  " + "─" * 96)

    for pc, pr, rc, rr, note in cases:
        loss, cr, rj = dpo_loss(torch.tensor([pc]), torch.tensor([pr]),
                                torch.tensor([rc]), torch.tensor([rr]), beta)
        margin = (cr - rj).item()
        print(f"  {pc:<12.1f}{pr:<10.1f}{rc:<10.1f}{rr:<10.1f}"
              f"{loss.item():<12.4f}{margin:<14.4f}{note}")

    print("""
  ★ 兩個要注意的地方

    1. 第一行：policy = ref 時，loss = -log σ(0) = 0.693。
       這是訓練的起點，跟獎勵模型一樣。

    2. 最後一行：ref 本來就偏好 chosen，policy 沒有進一步改善。
       loss 還是 0.693 —— ★ DPO 看的是「相對於 ref 的進步」，
       不是絕對的機率高低。這就是 KL 約束被內建進去的方式。
""")


def beta_effect():
    """β 在控制什麼。"""
    print("""
  β 是 DPO 唯一真正要調的超參數。

  它扮演的角色跟 PPO 裡的 KL 懲罰係數一樣：控制「可以離 ref 多遠」。
""")
    pc, pr, rc, rr = -8.0, -12.0, -10.0, -10.0
    print(f"  固定 log 機率：π(c)={pc}, π(r)={pr}, ref(c)={rc}, ref(r)={rr}\n")
    print(f"  {'β':<10}{'loss':<14}{'梯度強度（約）':<20}{'行為'}")
    print("  " + "─" * 62)

    for beta in [0.01, 0.05, 0.1, 0.3, 0.5, 1.0]:
        loss, cr, rj = dpo_loss(torch.tensor([pc]), torch.tensor([pr]),
                                torch.tensor([rc]), torch.tensor([rr]), beta)
        logits = beta * ((pc - pr) - (rc - rr))
        grad_scale = torch.sigmoid(-torch.tensor(logits)).item()
        note = ("★ 幾乎不受 ref 約束，容易過擬合" if beta <= 0.02 else
                "常用範圍" if beta <= 0.3 else
                "★ 約束很緊，模型幾乎不動")
        print(f"  {beta:<10}{loss.item():<14.4f}{grad_scale:<20.4f}{note}")

    print("""
  ★ 實務建議
    從 β = 0.1 開始。這是絕大多數論文和實作的預設值。

    β 太小的症狀：模型變得極端、開始輸出很怪的東西、重複率上升
    β 太大的症狀：訓練前後看不出差別

    ★ 監控什麼？
      chosen_reward 和 rejected_reward 的差距（margin）
      正常情況下 margin 應該穩定上升。
      如果 chosen_reward 也在下降，代表模型正在整體退化——
      這是 DPO 一個已知的問題，下面會講。
""")


def ppo_vs_dpo():
    print("""
  ┌──────────────────┬────────────────────────┬───────────────────────┐
  │                  │ PPO (RLHF)             │ DPO                   │
  ├──────────────────┼────────────────────────┼───────────────────────┤
  │ 需要幾個模型     │ ★ 4 個                 │ ★ 2 個                │
  │ 要訓練幾個       │ 2 個（policy + value） │ 1 個                  │
  │ 要獎勵模型嗎     │ ★ 要，得先訓練         │ ★ 不用                │
  │ 要生成嗎         │ ★ 要（rollout，很慢）  │ ★ 不用                │
  │ 超參數數量       │ 很多（10+）            │ 少（主要就 β）        │
  │ 訓練穩定性       │ 難調，容易崩           │ 穩定很多              │
  │ 實作複雜度       │ 高                     │ 低（loss 就十幾行）   │
  │ 效果上限         │ ★ 通常較高             │ 稍低但差距不大        │
  │ 資料利用         │ 可以持續 online 採樣   │ ★ 只能用離線資料      │
  └──────────────────┴────────────────────────┴───────────────────────┘

  ★ 什麼時候用哪個？

    個人開發者、小團隊、資源有限   -> DPO，沒有懸念
    有充足算力、要衝最好的效果     -> PPO 或 GRPO
    想快速驗證想法                 -> DPO

  ★ DPO 的已知問題（論文和實務都有討論）

    1. 容易把 chosen 和 rejected 的機率「一起壓低」
       因為 loss 只在乎「差距」，模型可以透過壓低 rejected 更多
       來降低 loss，結果連 chosen 也被拖下去。
       ★ 症狀是模型變得不敢講話、輸出變短變保守。
       解法：加一項 SFT loss（這叫 DPOP / RPO）。

    2. 只能用離線資料
       PPO 可以邊訓練邊生成新資料，DPO 只能用手上這批。
       資料分布跟模型當前狀態差太遠時，效果會打折。
       ★ 解法：Iterative DPO —— 訓一輪、用新模型生成、重新標註、再訓。
""")


def code_comparison():
    print("""
  程式碼長度對比（這是最直觀的差別）

  ── PPO 的核心（簡化版，實際還要更多）──────────────
      # 階段一：生成
      responses, old_logps = policy.generate(prompts)

      # 階段二：評分
      rewards = reward_model(prompts, responses)
      values = value_model(prompts, responses)
      ref_logps = ref_model(prompts, responses)

      # 階段三：KL 懲罰
      kl = old_logps - ref_logps
      rewards = rewards - beta * kl

      # 階段四：GAE + clipped update
      advantages = compute_gae(rewards, values, gamma, lam)
      for _ in range(ppo_epochs):
          new_logps = policy(prompts, responses)
          ratio = (new_logps - old_logps).exp()
          loss1 = ratio * advantages
          loss2 = ratio.clamp(1-eps, 1+eps) * advantages
          policy_loss = -torch.min(loss1, loss2).mean()
          value_loss = F.mse_loss(value_model(...), returns)
          (policy_loss + vf_coef * value_loss).backward()
          optimizer.step()

  ── DPO 的核心（完整版）─────────────────────────────
      pi_c = get_logps(policy(chosen))
      pi_r = get_logps(policy(rejected))
      with torch.no_grad():
          ref_c = get_logps(ref_model(chosen))
          ref_r = get_logps(ref_model(rejected))

      logits = beta * ((pi_c - pi_r) - (ref_c - ref_r))
      loss = -F.logsigmoid(logits).mean()
      loss.backward()
      optimizer.step()

  ★ 六行 vs 二十幾行，而且 DPO 沒有生成階段。
    這就是為什麼 DPO 一出來就迅速成為主流。
""")


def main():
    print("─" * 4 + " ★ DPO 的核心洞察 " + "─" * 46)
    the_insight()
    print("─" * 4 + " 手算 DPO loss " + "─" * 48)
    manual_demo()
    print("─" * 4 + " β 在控制什麼 " + "─" * 48)
    beta_effect()
    print("─" * 4 + " PPO vs DPO " + "─" * 50)
    ppo_vs_dpo()
    code_comparison()


if __name__ == "__main__":
    main()

"""
11.3　PPO：完整數學與實際訓練流程

執行：
    python -m ch11_alignment.src.ppo_math
"""
import torch
import torch.nn.functional as F


def terminology():
    """11.3.1　先把強化學習的術語對應清楚。"""
    print("""
  強化學習的術語，對應到語言模型是什麼

  ┌────────────────┬──────────────────────────────────────┐
  │ RL 術語        │ 在語言模型裡是什麼                   │
  ├────────────────┼──────────────────────────────────────┤
  │ Agent（代理）  │ 你的語言模型                         │
  │ State（狀態）  │ 目前已經生成的所有 token             │
  │ Action（動作） │ ★ 選下一個 token（動作空間 = 詞彙表）│
  │ Policy（策略） │ ★ 模型本身，π(token | 已生成的內容)  │
  │ Reward（獎勵） │ 獎勵模型給整段回答的分數             │
  │ Episode        │ 生成一整個回答，從 prompt 到 <eos>   │
  └────────────────┴──────────────────────────────────────┘

  ★ 兩個很不一樣的地方（跟玩遊戲的 RL 比）

    1. 動作空間超大
       下圍棋大約 361 個選擇，語言模型有 15 萬個（詞彙表大小）。

    2. ★ 獎勵極度稀疏
       生成 500 個 token，只有最後才拿到一個分數。
       中間 499 步都不知道自己做得好不好。

       這在 RL 裡叫「稀疏獎勵」，是最難處理的情況之一。
""")


def two_problems():
    """11.3.2　兩個問題，兩個解法。"""
    print("""
  問題一：獎勵的方差太大

    同一個 prompt，模型生成兩次可能拿到 3.2 和 3.5 分。
    這 0.3 的差距是「這次真的比較好」還是「隨機波動」？分不出來。

  ★ 解法一：優勢函數（Advantage）

      A = R - V(s)

    V(s) 是「價值函數」，預測「從這個狀態出發，平均能拿多少分」。
    A 就是「這次實際拿到的，比平均好多少」。

    這樣就把「絕對分數」變成「相對表現」，方差小很多。

    實作上，V 是另一個模型（value model / critic），
    通常跟 policy 共用底座，只是換一個 head。
    ★ 這就是為什麼 PPO 要同時載入四個模型：
        policy（訓練中的）、ref（凍住的原版）、reward、value

  問題二：一步更新太大，模型會崩掉

    RL 的更新方向來自採樣，噪音很大。
    如果一步走太遠，模型可能整個壞掉，而且救不回來
    （因為壞掉之後採樣出來的資料也是壞的，形成惡性循環）。

  ★ 解法二：Clipped Surrogate Objective（PPO 的核心）

      ratio = π_new(a|s) / π_old(a|s)

      L = min( ratio × A,  clip(ratio, 1-ε, 1+ε) × A )

    ε 通常是 0.2。

    意思是：
      如果新舊策略的比值超出 [0.8, 1.2] 這個範圍，
      就把它裁掉，不讓這一步走太遠。

    ★ 那個 min 很關鍵：它讓這個目標函數變成一個「悲觀下界」，
      保證更新不會過度樂觀。
""")


def clip_demo():
    """視覺化 clip 在做什麼。"""
    print(f"  ε = 0.2，所以 ratio 被限制在 [0.8, 1.2]\n")
    print(f"  {'ratio':<10}{'A (優勢)':<12}{'未裁剪':<14}{'裁剪後':<14}{'實際採用 (min)':<16}{'效果'}")
    print("  " + "─" * 86)

    eps = 0.2
    cases = [
        (1.0, 1.0), (1.1, 1.0), (1.5, 1.0), (3.0, 1.0),
        (0.9, 1.0), (0.5, 1.0),
        (1.5, -1.0), (0.5, -1.0),
    ]
    for ratio, A in cases:
        unclipped = ratio * A
        clipped = min(max(ratio, 1 - eps), 1 + eps) * A
        taken = min(unclipped, clipped)

        if A > 0 and ratio > 1 + eps:
            note = "好動作但更新太猛 -> 裁掉"
        elif A < 0 and ratio < 1 - eps:
            note = "壞動作但壓太狠 -> 裁掉"
        elif abs(ratio - 1) < 0.15:
            note = "更新幅度合理"
        else:
            note = "-"
        print(f"  {ratio:<10.1f}{A:<12.1f}{unclipped:<14.2f}{clipped:<14.2f}"
              f"{taken:<16.2f}{note}")

    print("""
  ★ 讀法
    A > 0（這個動作比平均好）：想提高它的機率，但不准提太多
    A < 0（這個動作比平均差）：想降低它的機率，但不准降太狠

    clip 就是一個「安全帶」，讓每一步都是小步前進。
""")


def kl_penalty():
    """11.3.3　KL 懲罰。"""
    print("""
  11.3.3　KL 懲罰，不准離原本的自己太遠

  ★ 為什麼需要這個？

    獎勵模型是一個有缺陷的代理指標（11.2.2 講的 Reward Hacking）。
    如果你放任模型無限制地去優化它，模型會找到獎勵模型的漏洞，
    生成一些分數超高但根本不是人話的東西。

    真實案例：有團隊發現模型學會了不斷重複某個特定句型，
    因為獎勵模型對那個句型評分特別高。

  ★ 解法：在獎勵裡減掉「跟原始模型的距離」

      R_total = R_reward_model - β × KL(π_new ‖ π_ref)

    π_ref 是 SFT 之後、還沒開始 RL 的模型，整個凍住不動。
    β 通常在 0.01 到 0.1 之間。

    意思是：你可以往獎勵高的方向走，但不准離原本的自己太遠。

  ★ β 怎麼調？
    β 太小 -> 模型走太遠，開始講廢話、鬼打牆（Reward Hacking）
    β 太大 -> 模型幾乎不動，RLHF 等於沒做

    實務上會用「自適應 KL」：監控 KL 值，
    超過目標就自動加大 β，低於目標就減小。

  ★ 這個「不准離原本太遠」的想法，在 DPO 裡會直接被寫進損失函數。
""")


def kl_demo():
    """KL 散度在實際的 logits 上長什麼樣。"""
    torch.manual_seed(0)
    vocab = 8

    ref_logits = torch.tensor([3.0, 2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0])
    ref_logp = ref_logits.log_softmax(-1)

    print(f"  {'情況':<28}{'KL(new‖ref)':<18}{'狀況'}")
    print("  " + "─" * 66)

    for name, shift in [
        ("完全沒變", 0.0),
        ("稍微偏移", 0.3),
        ("明顯偏移", 1.0),
        ("大幅偏移", 3.0),
        ("完全變了樣", 8.0),
    ]:
        new_logits = ref_logits.clone()
        new_logits[0] += shift          # 把某個 token 的機率往上推
        new_logp = new_logits.log_softmax(-1)
        kl = (new_logp.exp() * (new_logp - ref_logp)).sum().item()

        note = ("安全" if kl < 0.05 else
                "還好" if kl < 0.3 else
                "★ 該踩煞車了" if kl < 1.5 else "★ 模型已經跑掉了")
        print(f"  {name:<28}{kl:<18.6f}{note}")

    print("""
  實務上會在訓練 log 裡監控這個 KL 值。
  ★ 看到 KL 一路飆升，就是 Reward Hacking 開始的訊號。
""")


def four_stages():
    """11.3.4　PPO 實際上怎麼跑。"""
    print("""
  11.3.4　PPO 實際上怎麼跑

  # 階段一：生成（Rollout）
      拿一批 prompt，讓目前的 policy 生成回答。
      同時記下每一步的 log 機率（之後算 ratio 要用）。
      ★ 這一步最花時間，因為要真的做自迴歸生成。

  # 階段二：評分
      把 prompt + 回答餵給獎勵模型，得到分數。
      同時餵給 value model，得到每個位置的價值估計。

  # 階段三：算獎勵（含 KL 懲罰）
      R = reward_model_score - β × KL(policy ‖ ref)
      ★ 注意 KL 是逐 token 算的，reward 只有最後一個 token 有。

  # 階段四：算優勢並更新（同一批資料重複幾次）
      用 GAE 算優勢 A
      算 ratio = exp(new_logp - old_logp)
      用 clipped objective 更新 policy
      用 MSE 更新 value model
      ★ 同一批資料通常重複用 2~4 次（PPO 的 epoch），
        這是它比較 sample-efficient 的原因。

  ★ 四個模型同時在記憶體裡

    ┌──────────────┬──────────┬────────────────────────────┐
    │ 模型         │ 訓練嗎   │ 用途                       │
    ├──────────────┼──────────┼────────────────────────────┤
    │ Policy       │ ★ 是     │ 主角，我們要優化的          │
    │ Reference    │ 否（凍） │ 算 KL 懲罰的基準            │
    │ Reward Model │ 否（凍） │ 給分數                      │
    │ Value Model  │ ★ 是     │ 估計價值，用來算優勢        │
    └──────────────┴──────────┴────────────────────────────┘

    ★ 這就是 PPO 最大的實務痛點：
      微調一個 7B 模型，你要同時放四個 7B 模型。
      記憶體、程式複雜度、超參數數量，全部爆炸。

      這也是為什麼 DPO 一出來就迅速流行——它只要兩個模型。
""")


def memory_cost():
    print(f"  {'模型':<20}{'PPO 需要的記憶體（估計）':<32}{'DPO'}")
    print("  " + "─" * 66)
    for name, b in [("1B", 1), ("7B", 7), ("70B", 70)]:
        # policy(訓練:16x) + value(訓練:16x) + ref(2x) + reward(2x)
        ppo = b * (16 + 16 + 2 + 2)
        dpo = b * (16 + 2)
        print(f"  {name:<20}{f'約 {ppo} GB':<32}約 {dpo} GB")

    print("""
  ★ 粗估方式：fp16 推論每 1B 參數約 2 GB，
    全參數訓練（含梯度和 Adam 狀態）約 16 GB。

    PPO 要四個模型，其中兩個要訓練。
    DPO 只要兩個，其中一個要訓練。

    差了一半以上。加上 DPO 沒有生成階段（不用 rollout），
    訓練速度也快很多。
""")


def main():
    print("─" * 4 + " 11.3.1 術語對應 " + "─" * 46)
    terminology()
    print("─" * 4 + " 11.3.2 兩個問題兩個解法 " + "─" * 38)
    two_problems()
    print("─" * 4 + " Clip 在做什麼 " + "─" * 48)
    clip_demo()
    print("─" * 4 + " 11.3.3 KL 懲罰 " + "─" * 46)
    kl_penalty()
    kl_demo()
    print("─" * 4 + " 11.3.4 完整流程 " + "─" * 46)
    four_stages()
    print("─" * 4 + " 記憶體代價 " + "─" * 50)
    memory_cost()


if __name__ == "__main__":
    main()

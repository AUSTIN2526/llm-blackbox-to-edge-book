"""
11.2.2　獎勵模型，把人類的喜好變成數字

執行：
    python -m ch11_alignment.src.reward_model
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RewardModel(nn.Module):
    """獎勵模型的結構非常簡單。

    ★ 就是一個語言模型，把 lm_head（預測下一個字）換成一個
      輸出單一數字的線性層（value head）。

    輸入：prompt + response
    輸出：一個純量分數，代表「人類有多喜歡這個回答」

    通常拿 SFT 之後的模型當底座，因為它已經懂得回答的格式。
    """

    def __init__(self, backbone, hidden_size):
        super().__init__()
        self.backbone = backbone
        # 只輸出一個數字。這就是全部的差別。
        self.value_head = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, ids, attention_mask=None):
        h = self.backbone(ids)                      # (B, n, d)
        scores = self.value_head(h).squeeze(-1)     # (B, n)

        # ★ 取「最後一個真實 token」的分數當作整段的獎勵
        #   不能取 mean（padding 會稀釋），也不能取 [0]（那時候還沒讀到回答）
        if attention_mask is not None:
            last_idx = attention_mask.sum(1) - 1
        else:
            last_idx = torch.full((ids.size(0),), ids.size(1) - 1, device=ids.device)
        return scores.gather(1, last_idx.unsqueeze(1).long()).squeeze(1)


def bradley_terry_loss(reward_chosen, reward_rejected):
    """★ 獎勵模型的損失函數（Bradley-Terry 模型）。

        L = -log σ(r_chosen - r_rejected)

    ★ 關鍵洞察：這個公式裡沒有「絕對分數」，只有「分數差」。

      獎勵模型不預測「這個回答值 8.5 分」，
      它預測「A 比 B 好的機率」。

      因為人類標註者對絕對分數的一致性很差
      （你的 8 分可能是我的 6 分），
      但對「哪個比較好」的一致性高很多。

    也因為這樣，獎勵模型的分數是**相對的**，
    整體加減一個常數完全不影響結果。
    看到 r=3.2 不代表什麼，要看它跟別的比起來如何。
    """
    return -F.logsigmoid(reward_chosen - reward_rejected).mean()


def manual_calculation():
    """手算一次，看這個 loss 怎麼運作。"""
    print("""
  L = -log σ(r_chosen - r_rejected)

  σ 是 sigmoid，把分數差變成「chosen 比較好的機率」。
""")
    cases = [
        (5.0, 1.0, "模型很確定 chosen 比較好"),
        (1.0, 0.5, "模型覺得 chosen 稍微好一點"),
        (0.0, 0.0, "模型分不出來（最不確定）"),
        (0.5, 1.0, "★ 模型判斷錯了"),
        (1.0, 5.0, "★ 模型錯得很離譜"),
    ]

    print(f"  {'r_chosen':<12}{'r_rejected':<14}{'差距':<10}{'P(chosen贏)':<16}{'loss':<12}{'狀況'}")
    print("  " + "─" * 88)
    for rc, rr, note in cases:
        c = torch.tensor([rc])
        r = torch.tensor([rr])
        prob = torch.sigmoid(c - r).item()
        loss = bradley_terry_loss(c, r).item()
        print(f"  {rc:<12.1f}{rr:<14.1f}{rc-rr:<10.1f}{prob:<16.4f}{loss:<12.4f}{note}")

    print("""
  觀察
  ────
  差距越大、方向正確  -> loss 越接近 0
  分不出來（差距 0）  -> loss = -log(0.5) = 0.693
  判斷錯誤            -> loss 大幅上升

  ★ 注意 loss 只跟「差距」有關，跟絕對數值無關。
    r_chosen=5, r_rejected=1 和 r_chosen=105, r_rejected=101
    算出來的 loss 完全一樣。
""")


def training_loop_sketch():
    print("""
  訓練迴圈長這樣（完整版在章末專案）

      for batch in preference_data:
          # 同一個 prompt，兩個回答
          r_chosen   = reward_model(batch["prompt"] + batch["chosen"])
          r_rejected = reward_model(batch["prompt"] + batch["rejected"])

          loss = -F.logsigmoid(r_chosen - r_rejected).mean()

          loss.backward()
          optimizer.step()

  就這樣。程式碼比 SFT 還短。

  ★ 評估獎勵模型用什麼指標？
    準確率（accuracy）：在驗證集上，r_chosen > r_rejected 的比例。

    實務上好的獎勵模型大約有 70~75% 的準確率。
    ★ 為什麼不是 95%？因為人類自己對「哪個比較好」的一致性
      也大概只有 70~80%。獎勵模型不可能比它學的訊號更準。
""")


def reward_hacking():
    """★ 11.5.2 的重要議題，在這裡先講。"""
    print("""
  ★ Reward Hacking：獎勵模型最大的問題

  獎勵模型是一個「代理指標」，不是真正的人類偏好。
  當你用強化學習去猛烈優化這個代理指標時，
  模型會找到「騙過獎勵模型但人類不喜歡」的捷徑。

  真實觀察到的 Reward Hacking 行為：

    1. ★ 講廢話
       獎勵模型從資料裡學到「比較長的回答通常比較好」，
       模型就開始灌水、加一堆沒用的鋪陳。

    2. ★ 過度條列
       因為條列式的回答在標註時看起來比較「用心」。

    3. ★ 每次都加結尾總結
       「總結來說⋯」「希望這個回答對你有幫助！」

    4. 過度道歉、過度謹慎
       「這是一個很好的問題」「我理解你的困擾」

  ★ 你有沒有覺得這些行為很眼熟？
    現在的 AI 助理常常有這些毛病，這就是原因。

  怎麼緩解？
    1. KL 懲罰（11.3.3）—— 不准離原本的模型太遠
    2. 長度正規化 —— 在獎勵裡扣掉長度的影響
    3. 定期重新收集偏好資料，更新獎勵模型
    4. 用多個獎勵模型取平均

  ★ 這也是第 12 章 12.4.1 那個提醒的來源：
    用 AI 生成的資料做微調時，如果不校對，
    你等於把另一個模型的 Reward Hacking 後遺症複製到自己的模型上。
""")


def demo_with_tiny_model():
    """用一個極小的模型真的訓練一次獎勵模型。"""
    torch.manual_seed(0)

    class TinyBackbone(nn.Module):
        def __init__(self, vocab, dim):
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.rnn = nn.GRU(dim, dim, batch_first=True)

        def forward(self, ids):
            return self.rnn(self.emb(ids))[0]

    vocab, dim = 50, 32
    rm = RewardModel(TinyBackbone(vocab, dim), dim)
    opt = torch.optim.Adam(rm.parameters(), lr=1e-2)

    # 假的偏好資料：token id 平均值大的算「好」（一個可學的規則）
    def make_batch(n=32):
        chosen = torch.randint(25, 50, (n, 10))
        rejected = torch.randint(0, 25, (n, 10))
        return chosen, rejected

    print(f"  {'step':<10}{'loss':<14}{'準確率'}")
    print("  " + "─" * 36)
    for step in range(1, 201):
        c, r = make_batch()
        opt.zero_grad()
        rc, rr = rm(c), rm(r)
        loss = bradley_terry_loss(rc, rr)
        loss.backward()
        opt.step()

        if step % 40 == 0:
            with torch.no_grad():
                c2, r2 = make_batch(200)
                acc = (rm(c2) > rm(r2)).float().mean().item()
            print(f"  {step:<10}{loss.item():<14.4f}{acc:.2%}")

    print("""
  模型學會了區分。注意準確率是用「r_chosen > r_rejected 的比例」算的，
  這就是獎勵模型的標準評估指標。
""")


def main():
    print("─" * 4 + " ★ Bradley-Terry loss 手算 " + "─" * 34)
    manual_calculation()
    print("─" * 4 + " 訓練迴圈 " + "─" * 52)
    training_loop_sketch()
    print("─" * 4 + " 實際訓練一次 " + "─" * 48)
    demo_with_tiny_model()
    print("─" * 4 + " ★ Reward Hacking " + "─" * 46)
    reward_hacking()


if __name__ == "__main__":
    main()

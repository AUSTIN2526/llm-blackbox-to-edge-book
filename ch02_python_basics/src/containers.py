"""
2.2　容器與流程控制

四種容器怎麼選，以及推導式。執行：
    python -m ch02_python_basics.src.containers
"""


def demo_four_containers():
    """2.2.1　四種容器怎麼選。"""
    # list：有順序、可以改。最常用，資料集就是一個 list
    texts = ["這本書不錯", "看不懂", "終於有人講清楚了"]
    texts.append("再看一次")
    print("list  ", texts[0], "| 長度", len(texts))

    # tuple：有順序、不能改。形狀 shape 就是 tuple
    shape = (32, 128, 768)   # (batch, seq_len, hidden)
    print("tuple ", shape, "| 不能改，所以可以當字典的 key")

    # dict：查表。config、模型輸出、id2label 全都是 dict
    id2label = {0: "NEGATIVE", 1: "POSITIVE"}
    print("dict  ", id2label[1], "| 用 .get() 比較安全：", id2label.get(9, "UNKNOWN"))

    # set：去重複、查存在。清資料時的主力
    vocab = {"貓", "狗", "貓", "鳥"}
    print("set   ", vocab, "| 自動去重，而且 in 查詢是 O(1)")

    print("""
選擇原則
  要保順序、之後要改        -> list
  固定不變、要當 key        -> tuple
  要用名字查東西            -> dict
  只在乎有沒有、要去重複    -> set
""")


def demo_control_flow():
    """2.2.2　讓程式自己做決定。"""
    losses = [2.31, 1.87, 1.90, 1.42, 1.41, 1.41]

    best, patience, bad = float("inf"), 2, 0
    for epoch, loss in enumerate(losses, start=1):
        if loss < best - 1e-3:
            best, bad = loss, 0
            tag = "改善"
        else:
            bad += 1
            tag = f"沒進步 ({bad}/{patience})"

        print(f"epoch {epoch} | loss {loss:.4f} | {tag}")

        if bad >= patience:
            print("觸發 early stopping，提前結束")
            break
    else:
        # for-else：迴圈跑完沒 break 才執行。很少人知道，但很好用
        print("跑完全部 epoch，沒有提前停止")


def demo_comprehension():
    """2.2.3　推導式，一行取代五行。"""
    nums = [1, 2, 3, 4, 5, 6]

    # 傳統寫法
    out = []
    for n in nums:
        if n % 2 == 0:
            out.append(n ** 2)
    print("五行版本 ", out)

    # 推導式
    print("一行版本 ", [n ** 2 for n in nums if n % 2 == 0])

    # 字典推導式：建 vocab 的標準寫法（第 9 章會用到）
    words = ["the", "cat", "sat"]
    stoi = {w: i for i, w in enumerate(words)}
    itos = {i: w for w, i in stoi.items()}
    print("word->id ", stoi)
    print("id->word ", itos)

    # 巢狀推導式：攤平 batch。之後處理模型輸出常用
    batch = [[1, 2], [3, 4], [5, 6]]
    print("攤平　　 ", [x for row in batch for x in row])

    print("""
小提醒
  推導式好看，但不要巢三層以上，那時候寫成 for 迴圈反而比較好讀。
  另外，推導式會一次把結果全部做出來放在記憶體裡。
  資料量大的時候要用生成器（2.4.4），把中括號換成小括號就好。
""")


def main():
    for title, fn in [("2.2.1 四種容器", demo_four_containers),
                      ("2.2.2 流程控制", demo_control_flow),
                      ("2.2.3 推導式", demo_comprehension)]:
        print(f"\n{'─' * 4} {title} {'─' * 40}")
        fn()


if __name__ == "__main__":
    main()

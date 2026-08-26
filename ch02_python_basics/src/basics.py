"""
2.1　基本語法與資料型態

只挑之後會用到的部分。執行：
    python -m ch02_python_basics.src.basics
"""


def demo_types():
    """2.1.3　四種基本型態。"""
    a = 10           # int
    b = 3.14         # float
    c = "LLM"        # str
    d = True         # bool

    for v in (a, b, c, d):
        print(f"{str(v):<8} {type(v).__name__}")

    # 之後看模型輸出常常會遇到型態問題，先有概念
    print("\n注意 bool 其實是 int 的子類別：", isinstance(True, int))
    print("所以 sum([True, True, False]) =", sum([True, True, False]))
    print("這個特性在算準確率的時候超好用：(pred == label).sum()")


def demo_operators():
    """2.1.4　運算子，只有三個要特別記。"""
    print("整數除法 7 // 2 =", 7 // 2, "  ← 算 batch 數量會用到")
    print("取餘數　 7 %  2 =", 7 % 2, "  ← 每 N 步印一次 log 會用到")
    print("次方　　 2 ** 10 =", 2 ** 10, "  ← 算參數量、算 2 的次方會用到")


def demo_fstring():
    """2.1.5　f-string。訓練迴圈裡的 log 全靠它。"""
    epoch, loss, acc, lr = 3, 0.04217, 0.9834, 3e-5

    print(f"基本用法　 epoch={epoch} loss={loss}")
    print(f"小數位數　 loss={loss:.4f}")
    print(f"百分比　　 acc={acc:.2%}")
    print(f"科學記號　 lr={lr:.1e}")
    print(f"對齊　　　 |{'loss':<10}|{'acc':>10}|")
    print(f"千分位　　 params={6738415616:,}")
    print(f"除錯神器　 {loss=}")   # 會印出 loss=0.04217

    # 這行就是你之後每個訓練迴圈都會寫的東西
    print(f"\nEpoch {epoch:>3d} | loss {loss:.4f} | acc {acc:.2%} | lr {lr:.1e}")


def main():
    for title, fn in [("2.1.3 基本型態", demo_types),
                      ("2.1.4 運算子", demo_operators),
                      ("2.1.5 f-string", demo_fstring)]:
        print(f"\n{'─' * 4} {title} {'─' * 40}")
        fn()


if __name__ == "__main__":
    main()

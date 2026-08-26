"""
2.3　函式與物件導向 —— 這一節是整章最重要的

看完這一節，你就能看懂第 3 章開始每一個模型的寫法：

    class MyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 2)

        def forward(self, x):
            return self.fc(x)

    model = MyModel()
    y = model(x)          # <- 為什麼可以這樣呼叫？答案在 2.3.5

執行：
    python -m ch02_python_basics.src.oop
"""


# ─────────────────────────────────────────────────────────
# 2.3.1 / 2.3.2　函式、預設值、*args 與 **kwargs
# ─────────────────────────────────────────────────────────
def train_step(x, y, lr=1e-3, clip=None, verbose=False):
    """預設值讓呼叫端可以只寫必要的參數。

    Hugging Face 的 API 幾乎全是這種風格：
        model.generate(ids, max_new_tokens=50, temperature=0.7)
    後面那些不寫就用預設值。
    """
    return {"lr": lr, "clip": clip, "verbose": verbose}


def show_args(*args, **kwargs):
    """*args 收集位置參數成 tuple，**kwargs 收集關鍵字參數成 dict。"""
    print("  args  (tuple):", args)
    print("  kwargs (dict):", kwargs)


def demo_args_kwargs():
    show_args(1, 2, 3, lr=1e-4, epochs=3)

    # 反過來，用 * 和 ** 把容器拆開餵進去
    cfg = {"lr": 5e-5, "clip": 1.0, "verbose": True}
    print("\n  用 ** 拆字典：", train_step("x", "y", **cfg))

    print("""
  為什麼要學這個？因為第 8 章你會一直看到這種寫法：

      inputs = tokenizer("hello", return_tensors="pt")
      outputs = model(**inputs)

  那個 ** 就是把 {'input_ids': ..., 'attention_mask': ...}
  拆成 model(input_ids=..., attention_mask=...)。
""")


# ─────────────────────────────────────────────────────────
# 2.3.3　class，理解 nn.Module 的關鍵
# ─────────────────────────────────────────────────────────
class Counter:
    """最小的 class 範例。

    __init__ 是建構子，在 Counter() 的時候被呼叫。
    self 代表「這個實例自己」，是每個方法的第一個參數。
    """

    def __init__(self, start: int = 0):
        self.value = start          # 實例屬性，每個物件各自獨立
        self.history = [start]

    def add(self, n: int):
        self.value += n
        self.history.append(self.value)
        return self                 # 回傳 self 就可以串接：c.add(1).add(2)

    def __repr__(self):
        """print(物件) 的時候顯示什麼。除錯時很有幫助。"""
        return f"Counter(value={self.value}, steps={len(self.history)})"


# ─────────────────────────────────────────────────────────
# 2.3.4　繼承與 super()
# ─────────────────────────────────────────────────────────
class Layer:
    """假裝自己是 nn.Module 的極簡版本。"""

    def __init__(self, name: str = "layer"):
        self.name = name
        self._params = {}
        print(f"  [Layer.__init__] 幫 {name} 準備好參數容器")

    def register(self, key, value):
        self._params[key] = value

    def forward(self, x):
        raise NotImplementedError("子類別必須實作 forward")

    # ── 2.3.5 的關鍵就是這個 ──
    def __call__(self, x):
        """定義了 __call__，物件就可以像函式一樣被呼叫。

        PyTorch 的 nn.Module.__call__ 做的事情比這裡多，
        它會處理 hook、切換 train/eval 狀態，最後才呼叫你的 forward。

        這就是為什麼所有教學都叫你「不要直接呼叫 model.forward(x)，
        要寫 model(x)」——直接呼叫 forward 會跳過那些前置處理。
        """
        print(f"  [__call__] 先做前置處理，再轉呼叫 {self.name}.forward()")
        return self.forward(x)


class LinearLayer(Layer):
    """繼承 Layer，覆寫 forward。這就是 nn.Module 的使用方式。"""

    def __init__(self, w: float, b: float):
        super().__init__(name="linear")   # 一定要呼叫父類別的 __init__
        self.w = w
        self.b = b
        self.register("w", w)
        self.register("b", b)

    def forward(self, x):
        return self.w * x + self.b


def demo_oop():
    print("[1] 建立 Counter")
    c = Counter(10)
    c.add(5).add(-3)
    print("   ", c, "| history =", c.history)

    print("\n[2] 建立 LinearLayer（會先跑父類別的 __init__）")
    layer = LinearLayer(w=2.0, b=1.0)

    print("\n[3] 用 layer(x) 呼叫，而不是 layer.forward(x)")
    y = layer(3.0)
    print("    結果 =", y)

    print("""
[4] 對照組：PyTorch 的寫法完全一樣

    class MyModel(nn.Module):          # <- 繼承，對應 LinearLayer(Layer)
        def __init__(self):
            super().__init__()         # <- 一定要，對應這裡的 super()
            self.fc = nn.Linear(10, 2)

        def forward(self, x):          # <- 覆寫，對應這裡的 forward
            return self.fc(x)

    model = MyModel()
    y = model(x)                       # <- 走 __call__，不是直接 forward

你現在已經看得懂第 3 章之後的每一個模型定義了。
""")


def main():
    print("\n──── 2.3.2 *args 與 **kwargs " + "─" * 30)
    demo_args_kwargs()
    print("\n──── 2.3.3 ~ 2.3.5 class 與 __call__ " + "─" * 22)
    demo_oop()


if __name__ == "__main__":
    main()

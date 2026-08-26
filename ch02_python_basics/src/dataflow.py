"""
2.4　模組、例外處理與資料流

重點是 2.4.4 的生成器，那是 DataLoader 的核心概念。

執行：
    python -m ch02_python_basics.src.dataflow
"""
import json
import sys
import time
from functools import wraps
from pathlib import Path


# ─────────────────────────────────────────────────────────
# 2.4.2　例外處理，常見錯誤與救援
# ─────────────────────────────────────────────────────────
def demo_exceptions():
    # 情境一：檔案不存在
    try:
        Path("這個檔案不存在.txt").read_text()
    except FileNotFoundError as e:
        print(f"  FileNotFoundError -> 給預設值就好：{e.filename}")

    # 情境二：形狀不合（之後你會遇到一百次）
    try:
        import torch
        a = torch.randn(2, 3)
        b = torch.randn(4, 5)
        a @ b
    except ImportError:
        print("  （torch 未安裝，跳過形狀錯誤示範）")
    except RuntimeError as e:
        print(f"  RuntimeError -> 形狀對不上，第一件事永遠是印 shape")
        print(f"    {str(e)[:70]}...")

    # 情境三：顯示記憶體不足，這是最常見的訓練事故
    def train_with_oom_guard(batch_size):
        while batch_size >= 1:
            try:
                if batch_size > 8:                    # 假裝爆了
                    raise MemoryError("CUDA out of memory")
                print(f"  batch_size={batch_size} 成功跑起來")
                return batch_size
            except MemoryError:
                batch_size //= 2
                print(f"  OOM，自動降到 batch_size={batch_size}")
        raise RuntimeError("降到 1 還是爆，模型太大了")

    print("\n  自動降 batch size 的實用寫法：")
    train_with_oom_guard(32)

    print("""
  三個原則
    1. 只抓你預期得到的錯誤，不要寫 except: pass，那會把 bug 藏起來
    2. finally 一定會執行，用來關檔案、釋放資源
    3. 自己 raise 有意義的錯誤訊息，未來的你會感謝現在的你
""")


# ─────────────────────────────────────────────────────────
# 2.4.3　檔案讀寫與 JSON
# ─────────────────────────────────────────────────────────
def demo_file_io(tmp_dir: Path):
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # with 會自動關檔，即使中途出錯也一樣
    txt = tmp_dir / "demo.txt"
    with open(txt, "w", encoding="utf-8") as f:
        f.write("第一行\n第二行\n")

    with open(txt, encoding="utf-8") as f:
        print("  讀回來：", f.read().strip().replace("\n", " / "))

    # JSON：模型 config、資料集、訓練紀錄全都用它
    cfg = {"model": "bert-base", "lr": 5e-5, "epochs": 3, "layers": [768, 768]}
    jf = tmp_dir / "config.json"
    jf.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print("  JSON 讀回：", json.loads(jf.read_text(encoding="utf-8"))["lr"])

    # JSONL：一行一筆，資料集的標準格式（第 12 章微調資料就長這樣）
    jl = tmp_dir / "train.jsonl"
    rows = [{"instruction": "翻譯成英文", "input": "你好", "output": "Hello"},
            {"instruction": "翻譯成英文", "input": "再見", "output": "Goodbye"}]
    with open(jl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("  JSONL 一行一筆，這就是第 12 章微調資料集的格式")
    print("    ", jl.read_text(encoding="utf-8").splitlines()[0])
    print("""
  重點：encoding='utf-8' 一定要寫。
  Windows 預設不是 UTF-8，不寫的話中文會變亂碼，這是超級常見的坑。
""")


# ─────────────────────────────────────────────────────────
# 2.4.4　生成器與 yield，AI 資料處理的關鍵
# ─────────────────────────────────────────────────────────
def read_all(path: Path) -> list[str]:
    """一次全部讀進記憶體。檔案 50 GB 的時候，你的電腦會死掉。"""
    return path.read_text(encoding="utf-8").splitlines()


def read_lazy(path: Path):
    """一次只給一行。記憶體用量跟檔案大小完全無關。"""
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield line.rstrip("\n")


def batched(iterable, batch_size: int):
    """把任何可迭代物件切成一批一批。這就是 DataLoader 在做的事。"""
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:                      # 最後不足一批的也要吐出來
        yield batch


def demo_generator(tmp_dir: Path):
    path = tmp_dir / "corpus.txt"
    path.write_text("\n".join(f"第 {i} 句話" for i in range(1, 11)), encoding="utf-8")

    eager = read_all(path)
    lazy = read_lazy(path)

    print("  一次讀完 ->", type(eager).__name__, "，記憶體占用", sys.getsizeof(eager), "bytes")
    print("  生成器　 ->", type(lazy).__name__, "，記憶體占用", sys.getsizeof(lazy), "bytes")
    print("  （不管檔案是 10 行還是 10 億行，生成器都是這個大小）")

    print("\n  切批次（batch_size=3）：")
    for i, batch in enumerate(batched(read_lazy(path), 3)):
        print(f"    batch {i}: {batch}")

    print("""
  為什麼這是「AI 資料處理的關鍵」？

  因為訓練用的語料動輒幾十 GB，不可能一次載入。
  PyTorch 的 DataLoader、Hugging Face 的 streaming dataset，
  底層都是生成器。你在第 4 章寫的：

      for batch in dataloader:
          ...

  就是在對一個生成器做迭代。
""")


# ─────────────────────────────────────────────────────────
# 2.4.5　裝飾器與幾個實務小技巧
# ─────────────────────────────────────────────────────────
def timeit(fn):
    """裝飾器：不改動原函式，幫它加上計時功能。

    PyTorch 的 @torch.no_grad()、Python 的 @property，都是同一個機制。
    """
    @wraps(fn)                      # 保留原函式的名字和 docstring
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        print(f"  {fn.__name__} 耗時 {(time.perf_counter() - t0) * 1000:.2f} ms")
        return result
    return wrapper


@timeit
def slow_sum(n: int) -> int:
    return sum(range(n))


def demo_decorator_and_copy():
    slow_sum(1_000_000)

    print("""
  你之後最常看到的裝飾器：

      @torch.no_grad()            # 這段不要算梯度，省記憶體
      def evaluate(model, loader):
          ...

      with torch.no_grad():       # 等價寫法
          ...
""")

    # 淺拷貝的坑
    import copy
    original = {"layers": [1, 2, 3], "lr": 1e-3}
    shallow = original.copy()
    deep = copy.deepcopy(original)

    shallow["layers"].append(999)
    print("  改了 shallow['layers'] 之後：")
    print("    original:", original["layers"], "  <- 被連帶改到了")
    print("    deep    :", deep["layers"], "  <- 完全獨立")
    print("  改 config 之前先 deepcopy，這個坑我踩過不只一次。")


def main():
    tmp = Path(__file__).resolve().parent / "_tmp"
    blocks = [
        ("2.4.2 例外處理", lambda: demo_exceptions()),
        ("2.4.3 檔案與 JSON", lambda: demo_file_io(tmp)),
        ("2.4.4 生成器與 yield", lambda: demo_generator(tmp)),
        ("2.4.5 裝飾器與拷貝", lambda: demo_decorator_and_copy()),
    ]
    for title, fn in blocks:
        print(f"\n{'─' * 4} {title} {'─' * 40}")
        fn()

    # 收拾現場
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

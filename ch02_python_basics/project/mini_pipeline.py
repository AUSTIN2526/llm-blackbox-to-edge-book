"""
第 2 章　章末專案：迷你資料前處理流水線
==========================================

做什麼
------
把一份原始的文字資料（JSONL），經過「讀取 -> 清洗 -> 過濾 -> 去重 -> 切批次」
的流程，變成可以直接餵給模型的批次資料。

為什麼值得做
------------
1. 這條流水線的形狀，跟第 12 章準備微調資料集時完全一樣
2. 它把這一章的每一個主題都用上了：
   生成器（串接不爆記憶體）、推導式、class（可組合的步驟）、
   例外處理（壞資料不要讓整個程式死掉）、JSON 讀寫、裝飾器（統計）
3. 全程用生成器串接，就算資料有 100 GB 也跑得動

執行
----
    python ch02_python_basics/project/mini_pipeline.py --demo
    python ch02_python_basics/project/mini_pipeline.py -i data.jsonl -o clean.jsonl
"""
import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


# ─────────────────────────────────────────────────────────
# 步驟定義：每一步都是一個 class，都吃生成器、吐生成器
# ─────────────────────────────────────────────────────────
class Step:
    """所有步驟的基底類別。

    這裡刻意用了第 2 章的 __call__ ——
    定義了 __call__ 之後，step(data) 就可以直接呼叫，
    跟 PyTorch 的 model(x) 是同一個機制。
    """

    name = "step"

    def __init__(self):
        self.stats = Counter()

    def process(self, rows: Iterable[dict]) -> Iterator[dict]:
        raise NotImplementedError

    def __call__(self, rows: Iterable[dict]) -> Iterator[dict]:
        return self.process(rows)

    def report(self) -> str:
        detail = "  ".join(f"{k}={v}" for k, v in self.stats.items())
        return f"{self.name:<16} {detail}"


class LoadJSONL(Step):
    """從 JSONL 讀資料。壞掉的行跳過，不要讓一行壞資料弄死整個流程。"""

    name = "載入"

    def __init__(self, path: Path):
        super().__init__()
        self.path = path

    def process(self, rows=None) -> Iterator[dict]:
        with open(self.path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                    self.stats["ok"] += 1
                except json.JSONDecodeError:
                    self.stats["壞行"] += 1
                    print(f"    [警告] 第 {lineno} 行不是合法 JSON，已跳過")


class Normalize(Step):
    """清洗文字：全形轉半形、壓縮空白、去掉控制字元。

    看起來瑣碎，但第 9 章你會發現，
    tokenizer 對 '　' 跟 ' ' 是當成不同東西的。
    """

    name = "正規化"
    _WS = re.compile(r"\s+")
    _CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

    def __init__(self, field: str = "text"):
        super().__init__()
        self.field = field

    def process(self, rows: Iterable[dict]) -> Iterator[dict]:
        for row in rows:
            text = row.get(self.field, "")
            before = text
            text = unicodedata.normalize("NFKC", text)   # 全形 -> 半形
            text = self._CTRL.sub("", text)
            text = self._WS.sub(" ", text).strip()
            if text != before:
                self.stats["有改動"] += 1
            row[self.field] = text
            yield row


class FilterByLength(Step):
    """過濾長度。太短的沒資訊，太長的會讓 batch 塞滿 padding。

    第 12 章 12.4.1 講資料集準備時，第一件事就是看長度分布。
    """

    name = "長度過濾"

    def __init__(self, field="text", min_len=2, max_len=512):
        super().__init__()
        self.field, self.min_len, self.max_len = field, min_len, max_len

    def process(self, rows: Iterable[dict]) -> Iterator[dict]:
        for row in rows:
            n = len(row.get(self.field, ""))
            if n < self.min_len:
                self.stats["太短"] += 1
            elif n > self.max_len:
                self.stats["太長"] += 1
            else:
                self.stats["保留"] += 1
                yield row


class Deduplicate(Step):
    """去重複。用 set，因為 in 查詢是 O(1)（2.2.1 講過的）。

    真實語料裡重複率高得嚇人，不去重會讓模型過度記憶那幾筆。
    """

    name = "去重複"

    def __init__(self, field: str = "text"):
        super().__init__()
        self.field = field
        self.seen: set[str] = set()

    def process(self, rows: Iterable[dict]) -> Iterator[dict]:
        for row in rows:
            key = row.get(self.field, "")
            if key in self.seen:
                self.stats["重複"] += 1
                continue
            self.seen.add(key)
            self.stats["唯一"] += 1
            yield row


class Batch(Step):
    """切批次。這就是 DataLoader 的最小版本（2.4.4 的 batched）。"""

    name = "切批次"

    def __init__(self, batch_size: int = 4):
        super().__init__()
        self.batch_size = batch_size

    def process(self, rows: Iterable[dict]) -> Iterator[list[dict]]:
        batch = []
        for row in rows:
            batch.append(row)
            if len(batch) == self.batch_size:
                self.stats["完整批次"] += 1
                yield batch
                batch = []
        if batch:
            self.stats["尾批"] += 1
            yield batch


# ─────────────────────────────────────────────────────────
# 流水線：把步驟串起來
# ─────────────────────────────────────────────────────────
class Pipeline:
    """把一連串 Step 串接起來。

    因為每個步驟都是生成器，資料是一筆一筆流過去的，
    不會有任何一個時刻整份資料躺在記憶體裡。
    """

    def __init__(self, *steps: Step):
        self.steps = steps

    def run(self, source=None):
        stream = source
        for step in self.steps:
            stream = step(stream)
        return stream

    def report(self):
        print("\n── 流水線統計 " + "─" * 42)
        for step in self.steps:
            print("  " + step.report())


# ─────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────
DEMO_ROWS = [
    {"id": 1, "text": "　這本書  終於  講清楚了　", "label": 1},
    {"id": 2, "text": "看不懂", "label": 0},
    {"id": 3, "text": "看不懂", "label": 0},          # 重複
    {"id": 4, "text": "好", "label": 1},              # 太短
    {"id": 5, "text": "Ｔｒａｎｓｆｏｒｍｅｒ 很重要", "label": 1},  # 全形
    {"id": 6, "text": "字" * 600, "label": 1},        # 太長
    {"id": 7, "text": "LoRA 讓一張卡也能微調", "label": 1},
    {"id": 8, "text": "Attention 到底在注意什麼", "label": 1},
]


def make_demo_file(path: Path):
    with open(path, "w", encoding="utf-8") as f:
        for r in DEMO_ROWS:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.write("{ 這行是壞掉的 JSON\n")     # 故意放一行壞資料
    print(f"已產生示範資料：{path}（含 1 行故意壞掉的資料）\n")


def main():
    ap = argparse.ArgumentParser(description="迷你資料前處理流水線")
    ap.add_argument("-i", "--input", type=Path, help="輸入 JSONL")
    ap.add_argument("-o", "--output", type=Path, help="輸出 JSONL（不給就只印出來）")
    ap.add_argument("--demo", action="store_true", help="用內建示範資料跑一次")
    ap.add_argument("--batch-size", type=int, default=3)
    ap.add_argument("--min-len", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=512)
    args = ap.parse_args()

    if args.demo:
        args.input = Path(__file__).parent / "_demo.jsonl"
        make_demo_file(args.input)
    if not args.input:
        ap.error("請給 --input，或用 --demo 跑示範")

    pipe = Pipeline(
        LoadJSONL(args.input),
        Normalize(field="text"),
        FilterByLength("text", args.min_len, args.max_len),
        Deduplicate("text"),
        Batch(args.batch_size),
    )

    print("── 處理結果 " + "─" * 44)
    kept = []
    for i, batch in enumerate(pipe.run()):
        print(f"  batch {i}（{len(batch)} 筆）")
        for row in batch:
            preview = row["text"][:40] + ("…" if len(row["text"]) > 40 else "")
            print(f"    id={row['id']:<3} label={row.get('label')} | {preview}")
            kept.append(row)

    pipe.report()
    print(f"\n  原始 {len(DEMO_ROWS) if args.demo else '?'} 筆 -> 保留 {len(kept)} 筆")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  已寫出 {args.output}")

    print("""
── 這條流水線之後會變成什麼 ──────────────────────
  第 4 章  換成 PyTorch 的 Dataset + DataLoader
  第 9 章  Normalize 這一步會併進 tokenizer 的 normalizer
  第 12 章 換成 datasets.load_dataset().map()，形狀完全一樣

  你現在寫的每一個 Step，在真實專案裡都有對應的東西。
""")


if __name__ == "__main__":
    main()

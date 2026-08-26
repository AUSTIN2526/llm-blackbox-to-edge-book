"""
第 1 章　章末專案：AI 實驗室健檢報告產生器
=============================================

做什麼
------
跑一次就產出一份 Markdown 報告，內容包含你的 Python 版本、
套件清單、GPU 狀況，以及「你現在能跑到第幾章」的判定。

為什麼值得做
------------
1. 你之後在別人電腦、雲端 GPU、Colab 上重建環境時，這支程式可以直接複製過去
2. 貼到 GitHub Issue 或群組發問時，附上這份報告，別人才知道怎麼幫你
3. 它會用到第 2 章的 f-string、字典、檔案讀寫、例外處理，是很好的暖身

執行
----
    python ch01_environment/project/lab_report.py
    python ch01_environment/project/lab_report.py -o my_env.md
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ch01_environment.src.env_report import collect

# 每個里程碑需要哪些套件
MILESTONES = [
    ("第 1~2 章（環境與 Python 基礎）", []),
    ("第 3~7 章（DNN 到 Transformer）", ["numpy", "torch"]),
    ("第 8~10 章（BERT / GPT / 現代 LLM）", ["numpy", "torch", "transformers"]),
    ("第 11 章（對齊：RM / DPO）", ["torch", "transformers", "datasets", "trl"]),
    ("第 12 章（LoRA 微調）", ["torch", "transformers", "datasets", "peft", "accelerate"]),
]


def judge_progress(pkgs: list[dict]) -> list[tuple[str, bool, list[str]]]:
    """判斷每個里程碑能不能跑，順便列出缺什麼。"""
    installed = {p["name"] for p in pkgs if p["installed"]}
    result = []
    for label, needs in MILESTONES:
        missing = [n for n in needs if n not in installed]
        result.append((label, not missing, missing))
    return result


def render(data: dict) -> str:
    py, sysinfo, pkgs, gpu = data["python"], data["system"], data["packages"], data["gpu"]
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# AI 實驗室健檢報告",
        "",
        f"產生時間：{now}",
        "",
        "## 1. 基本環境",
        "",
        "| 項目 | 內容 |",
        "|---|---|",
        f"| 作業系統 | {sysinfo['os']} {sysinfo['release']} ({sysinfo['machine']}) |",
        f"| Python 版本 | {py['version']} ({py['implementation']}) |",
        f"| 直譯器路徑 | `{py['executable']}` |",
        f"| 虛擬環境 | {'是，很好' if py['in_venv'] else '否，建議用 venv 開一個房間'} |",
        f"| 運算後端 | **{gpu['backend'].upper()}** — {gpu['detail']} |",
        "",
    ]

    if data.get("nvidia_smi"):
        lines += ["```", f"nvidia-smi: {data['nvidia_smi']}", "```", ""]

    lines += [
        "## 2. 套件清單",
        "",
        "| 套件 | 狀態 | 版本 | 需要的章節 |",
        "|---|---|---|---|",
    ]
    for p in pkgs:
        mark = "已安裝" if p["installed"] else "**未安裝**"
        lines.append(f"| `{p['name']}` | {mark} | {p['version']} | {p['needed_at']} |")

    lines += ["", "## 3. 你現在能跑到第幾章", ""]
    for label, ok, missing in judge_progress(pkgs):
        if ok:
            lines.append(f"- ✅ {label}")
        else:
            lines.append(f"- ❌ {label} — 缺：`{'`, `'.join(missing)}`")

    missing_all = sorted({m for _, _, ms in judge_progress(pkgs) for m in ms})
    if missing_all:
        lines += [
            "",
            "### 一鍵補齊",
            "",
            "```bash",
            f"pip install {' '.join(missing_all)}",
            "```",
        ]

    if gpu["backend"] == "cpu":
        lines += [
            "",
            "### 沒有 GPU 怎麼辦",
            "",
            "- 第 1~9 章：完全沒問題，本書範例都刻意做得很小",
            "- 第 10~12 章：所有腳本都支援 `--tiny`，用極小模型跑通流程",
            "- 想真的訓練：Google Colab 免費 T4、Kaggle 每週 30 小時 P100",
        ]

    lines += ["", "---", "", "由第 1 章章末專案 `lab_report.py` 自動產生。"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="產生 AI 實驗室健檢報告")
    ap.add_argument("-o", "--output", default="env_report.md", help="輸出檔名")
    ap.add_argument("--print", action="store_true", dest="to_stdout",
                    help="只印到畫面，不寫檔")
    args = ap.parse_args()

    report = render(collect())

    if args.to_stdout:
        print(report)
        return

    path = Path(args.output)
    path.write_text(report, encoding="utf-8")
    print(f"報告已寫入 {path.resolve()}")
    print("直接用編輯器或 GitHub 預覽它，也可以貼到 Issue 裡求救。")


if __name__ == "__main__":
    main()

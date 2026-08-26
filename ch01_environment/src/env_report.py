"""
收集環境資訊，給章末專案用。

單獨執行也可以：
    python -m ch01_environment.src.env_report
"""
import importlib
import platform
import shutil
import subprocess
import sys

# 這本書會用到的套件，以及第幾章開始需要
PACKAGES = [
    ("numpy", "第 3 章起"),
    ("torch", "第 3 章起"),
    ("transformers", "第 8 章起"),
    ("datasets", "第 9 章起"),
    ("tokenizers", "第 9 章起"),
    ("peft", "第 12 章"),
    ("accelerate", "第 12 章"),
    ("trl", "第 11、12 章"),
    ("bitsandbytes", "第 12 章 QLoRA（選配）"),
    ("matplotlib", "全書畫圖"),
    ("sklearn", "第 4、9 章"),
]


def python_info() -> dict:
    v = sys.version_info
    return {
        "version": f"{v.major}.{v.minor}.{v.micro}",
        "executable": sys.executable,
        "implementation": platform.python_implementation(),
        "in_venv": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
    }


def system_info() -> dict:
    return {
        "os": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
    }


def package_info() -> list[dict]:
    rows = []
    for name, needed_at in PACKAGES:
        try:
            mod = importlib.import_module(name)
            rows.append({
                "name": name,
                "installed": True,
                "version": getattr(mod, "__version__", "?"),
                "needed_at": needed_at,
            })
        except Exception:
            rows.append({"name": name, "installed": False,
                         "version": "-", "needed_at": needed_at})
    return rows


def gpu_info() -> dict:
    info = {"backend": "cpu", "detail": "沒有偵測到 GPU，CPU 可以跑完第 1~9 章"}
    try:
        import torch
    except ImportError:
        info["detail"] = "PyTorch 未安裝，無法判斷"
        return info

    if torch.cuda.is_available():
        i = 0
        info["backend"] = "cuda"
        info["detail"] = (f"{torch.cuda.get_device_name(i)}，"
                          f"{torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB，"
                          f"CUDA {torch.version.cuda}")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        info["backend"] = "mps"
        info["detail"] = "Apple Silicon GPU（MPS）可用"
    return info


def nvidia_smi() -> str | None:
    """有 nvidia-smi 就順手抓一行摘要。"""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def collect() -> dict:
    return {
        "python": python_info(),
        "system": system_info(),
        "packages": package_info(),
        "gpu": gpu_info(),
        "nvidia_smi": nvidia_smi(),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(collect(), ensure_ascii=False, indent=2))

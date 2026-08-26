"""
第 1 章 1.3.6　最後的健康檢查

執行：
    python setup_check.py

這支程式會幫你確認四件事：
1. Python 版本對不對
2. PyTorch 裝好了沒、看不看得到 GPU
3. Hugging Face 三兄弟在不在
4. 能不能真的跑一次推論
"""
import platform
import sys

OK, FAIL, WARN = "[ OK ]", "[FAIL]", "[WARN]"


def check_python():
    v = sys.version_info
    print(f"{OK if (3, 9) <= (v.major, v.minor) < (3, 13) else WARN} "
          f"Python {v.major}.{v.minor}.{v.micro}  ({platform.system()} {platform.machine()})")
    if not ((3, 9) <= (v.major, v.minor) < (3, 13)):
        print("       建議使用 Python 3.10 ~ 3.12，太新的版本套件常常還沒跟上")


def check_torch():
    try:
        import torch
    except ImportError:
        print(f"{FAIL} PyTorch 沒裝到，請到 https://pytorch.org 選你的安裝指令")
        return None

    print(f"{OK} PyTorch {torch.__version__}")

    if torch.cuda.is_available():
        print(f"{OK} CUDA 可用：{torch.cuda.get_device_name(0)}  "
              f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        print(f"{OK} Apple MPS 可用（M 系列晶片）")
    else:
        print(f"{WARN} 只有 CPU。第 1~9 章完全沒問題，第 10~12 章請加 --tiny")
    return torch


def check_hf():
    for name in ("transformers", "datasets", "tokenizers"):
        try:
            mod = __import__(name)
            print(f"{OK} {name} {getattr(mod, '__version__', '?')}")
        except ImportError:
            print(f"{FAIL} {name} 沒裝到：pip install {name}")


def smoke_test(torch):
    """真的算一次，確認不是裝好看的。"""
    if torch is None:
        return
    x = torch.randn(2, 3)
    w = torch.randn(3, 4, requires_grad=True)
    y = (x @ w).sum()
    y.backward()
    print(f"{OK} 前向 + 反向傳播測試通過，梯度形狀 {tuple(w.grad.shape)}")


def main():
    print("=" * 56)
    print(" AI 實驗室健康檢查")
    print("=" * 56)
    check_python()
    torch = check_torch()
    check_hf()
    smoke_test(torch)
    print("=" * 56)
    print(" 全部 [ OK ] 就可以開始了。有 [FAIL] 請先補裝套件。")
    print("=" * 56)


if __name__ == "__main__":
    main()

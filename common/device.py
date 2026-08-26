"""挑選運算裝置。NVIDIA 顯卡用 cuda、Mac M 系列用 mps、都沒有就 cpu。"""


def get_device(prefer: str | None = None):
    import torch

    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device=None) -> str:
    import torch

    device = device or get_device()
    if device.type == "cuda":
        i = device.index or 0
        name = torch.cuda.get_device_name(i)
        mem = torch.cuda.get_device_properties(i).total_memory / 1e9
        return f"cuda:{i}  {name}  {mem:.1f} GB"
    if device.type == "mps":
        return "mps  Apple Silicon GPU"
    return "cpu"

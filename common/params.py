"""參數量統計。第 12 章那個「萬分之六」就是用這裡算出來的。"""


def count_params(model, trainable_only: bool = False) -> int:
    ps = model.parameters()
    if trainable_only:
        ps = (p for p in ps if p.requires_grad)
    return sum(p.numel() for p in ps)


def param_report(model, title: str = "參數統計") -> dict:
    total = count_params(model)
    train = count_params(model, trainable_only=True)
    ratio = train / total if total else 0.0

    print(f"── {title} " + "─" * max(0, 40 - len(title)))
    print(f"總參數量　　{total:>15,}")
    print(f"可訓練參數　{train:>15,}  ({ratio:.4%})")
    print(f"凍結參數　　{total - train:>15,}")

    # 推論時 float16 的粗估：每 10 億參數約 2 GB
    print(f"推論估計　　{total * 2 / 1e9:>15.2f} GB (fp16)")
    return {"total": total, "trainable": train, "ratio": ratio}

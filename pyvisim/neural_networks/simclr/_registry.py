"""Width multipliers for SimCLRv1's ImageNet ResNet-50 encoders."""

MODEL_WIDTHS = {"resnet50-1x": 1, "resnet50-2x": 2, "resnet50-4x": 4}


def available_variants() -> list[str]:
    """Return the supported names in increasing width order."""
    return list(MODEL_WIDTHS)


def get_width(variant: str) -> int:
    """Resolve a checkpoint variant without constructing a network."""
    if variant not in MODEL_WIDTHS:
        raise ValueError(
            f"Unknown SimCLR variant {variant!r}. Choose from {', '.join(available_variants())}."
        )
    return MODEL_WIDTHS[variant]

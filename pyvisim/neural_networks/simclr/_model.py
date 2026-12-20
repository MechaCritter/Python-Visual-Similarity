"""Pooled SimCLRv1 backbones compatible with tonylins/simclr-converter."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from ..._errors import MissingModuleFromExtraMessage
from ...lazy_import import OptionalImport
from ._registry import get_width

with OptionalImport(
    err_msg=str(MissingModuleFromExtraMessage(module="torch", extra="nn"))
) as _torch_import:
    import torch
    from torch import nn
    from torchvision.models.resnet import Bottleneck


def build_backbone(variant: str) -> nn.Sequential:
    """Build a ResNet-50 ending at global average pooling, without either head."""
    _torch_import.check()
    # SimCLR widens every stage, including the stem and residual outputs.
    # torchvision's wide_resnet50_2 widens only the inner bottleneck channels.
    channels = 64 * get_width(variant)
    layers: OrderedDict[str, nn.Module] = OrderedDict(
        conv1=nn.Conv2d(3, channels, 7, stride=2, padding=3, bias=False),
        bn1=nn.BatchNorm2d(channels),
        relu=nn.ReLU(inplace=True),
        maxpool=nn.MaxPool2d(3, stride=2, padding=1),
    )
    inputs = channels
    for stage, depth in enumerate((3, 4, 6, 3)):
        planes = channels * (2**stage)
        outputs = planes * Bottleneck.expansion
        stride = 2 if stage else 1
        shortcut = nn.Sequential(
            nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False),
            nn.BatchNorm2d(outputs),
        )
        layers[f"layer{stage + 1}"] = nn.Sequential(
            Bottleneck(inputs, planes, stride=stride, downsample=shortcut),
            *(Bottleneck(outputs, planes) for _ in range(depth - 1)),
        )
        inputs = outputs
    layers["avgpool"] = nn.AdaptiveAvgPool2d(1)
    layers["flatten"] = nn.Flatten(1)
    return nn.Sequential(layers)


def load_backbone_weights(model: nn.Module, checkpoint: str | Path) -> None:
    """Load a converted PyTorch checkpoint or a raw backbone state dictionary."""
    _torch_import.check()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(weights, dict):
        raise ValueError("Expected a SimCLR state dictionary")
    state = weights.get("state_dict", weights)
    if not isinstance(state, dict):
        raise ValueError("Expected a SimCLR state dictionary")
    # The converted ImageNet weights include a classifier. Some training
    # checkpoints also carry a projection MLP used only for contrastive loss.
    backbone = {
        key: value
        for key, value in state.items()
        if not key.startswith(("fc.", "projector.", "projection_head."))
    }
    model.load_state_dict(backbone, strict=True)

"""Image embeddings from SimCLRv1's pooled ResNet features."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from PIL import Image

from ...base import SerializableImageEmbedder
from ...typing import Float32NumpyArray, UInt8NumpyArray
from ._registry import get_width


class SimCLREmbedder(SerializableImageEmbedder):
    """Encode images using a converted SimCLRv1 ResNet-50 checkpoint.

    :param checkpoint: Local PyTorch weights converted with
        `simclr-converter <https://github.com/tonylins/simclr-converter>`_.
    :param variant: One of ``resnet50-1x``, ``resnet50-2x``, ``resnet50-4x``.
    :param device: Torch device or None for automatic selection.
    :param normalize: L2-normalize the pooled embeddings.
    :param similarity_func: Similarity function used to compare embeddings.
    :param batch_size: Images per inference batch, or -1 for a single batch.
    """

    __format_version__: ClassVar[int] = 1
    __state_keys__: ClassVar[frozenset[str]] = (
        SerializableImageEmbedder.__state_keys__ | {"config", "state_dict"}
    )

    def __init__(
        self,
        checkpoint: str | Path,
        variant: str = "resnet50-1x",
        *,
        device: str | None = None,
        normalize: bool = True,
        similarity_func: str = "cosine",
        batch_size: int = 16,
    ) -> None:
        from ._model import load_backbone_weights

        super().__init__(
            similarity_func=similarity_func, normalize=normalize, batch_size=batch_size
        )
        self._build(variant, device)
        load_backbone_weights(self._model, checkpoint)

    def _build(self, variant: str, device: str | None) -> None:
        from torchvision import transforms

        from ...utils.torch_utils import resolve_device
        from ._model import build_backbone

        self._variant = variant
        self._device = resolve_device(device)
        self._model = build_backbone(variant).eval().to(self._device)
        # The converter evaluates on RGB in [0, 1] without ImageNet standardization.
        self._transform = transforms.Compose(
            [transforms.Resize(256), transforms.CenterCrop(256), transforms.ToTensor()]
        )

    @property
    def variant(self) -> str:
        """Name of the loaded ResNet-50 width variant."""
        return self._variant

    @property
    def embedding_dim(self) -> int:
        """Number of channels after global pooling."""
        return 2048 * get_width(self._variant)

    @property
    def device(self) -> str:
        """Device used for inference."""
        return self._device

    def _embed(self, images: list[UInt8NumpyArray]) -> Float32NumpyArray:
        import torch

        with torch.inference_mode():
            batch = torch.stack(
                [
                    self._transform(Image.fromarray(image).convert("RGB"))
                    for image in images
                ]
            )
            features = self._model(batch.to(self._device))
            return np.asarray(features.cpu().numpy(), dtype=np.float32)

    def _state(self) -> dict[str, Any]:
        from ...utils.torch_utils import encode_state_dict

        return {
            "similarity_func": self._similarity_func_name,
            "normalize": self.normalize,
            "batch_size": self.batch_size,
            "config": {"variant": self.variant, "device": self.device},
            "state_dict": encode_state_dict(self._model),
        }

    @classmethod
    def from_dict(cls, state: dict[str, Any], **kwargs: Any) -> SimCLREmbedder:
        """Restore from embedded weights without reopening the original checkpoint."""
        from ...utils.torch_utils import decode_state_dict

        cls._reject_unsupported_kwargs(kwargs)
        embedder = cls.__new__(cls)
        SerializableImageEmbedder.__init__(
            embedder,
            similarity_func=state["similarity_func"],
            normalize=state["normalize"],
            batch_size=state["batch_size"],
        )
        embedder._build(state["config"]["variant"], state["config"]["device"])
        embedder._model.load_state_dict(decode_state_dict(state["state_dict"]))
        return embedder

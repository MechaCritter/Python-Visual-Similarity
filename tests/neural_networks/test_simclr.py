"""Offline tests for the SimCLR image encoder."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torchvision.models import resnet50

from pyvisim.base import SerializableImageEmbedder
from pyvisim.neural_networks import SimCLREmbedder
from pyvisim.neural_networks.simclr import available_variants
from pyvisim.neural_networks.simclr._model import build_backbone, load_backbone_weights


def test_simclr_model_import_is_deferred() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import pyvisim; assert 'torch' not in sys.modules; "
            "from pyvisim.neural_networks import SimCLREmbedder; "
            "assert 'pyvisim.neural_networks.simclr._model' not in sys.modules",
        ],
        check=True,
    )


@pytest.mark.parametrize("width", [1, 2, 4])
def test_stage_widths_and_pooled_output(width: int) -> None:
    variant = f"resnet50-{width}x"
    assert variant in available_variants()
    # Infer all shapes without allocating the 4x network's parameters.
    with torch.device("meta"):
        model = build_backbone(variant).eval()
        assert model.conv1.out_channels == 64 * width
        assert model(torch.empty(2, 3, 256, 256)).shape == (2, 2048 * width)


def test_unknown_variant_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown SimCLR variant"):
        build_backbone("resnet50-3x")


def test_strict_backbone_loading(tmp_path: Path) -> None:
    path = tmp_path / "missing.pth"
    torch.save({}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_backbone_weights(torch.nn.Linear(2, 3), path)


def test_pooled_features_and_offline_round_trip(tmp_path: Path) -> None:
    # A standard 1x ResNet has the same backbone keys as the converted checkpoint.
    reference = resnet50(weights=None).eval()
    checkpoint = tmp_path / "converted.pth"
    state = reference.state_dict()
    state["projection_head.weight"] = torch.zeros(2, 2048)
    torch.save({"state_dict": state}, checkpoint)
    reference.fc = torch.nn.Identity()

    embedder = SimCLREmbedder(checkpoint, device="cpu", normalize=False, batch_size=1)
    image = np.full((256, 256, 3), 128, dtype=np.uint8)
    with torch.inference_mode():
        expected = reference(torch.full((1, 3, 256, 256), 128 / 255)).numpy()
    actual = embedder.embed(image)
    assert actual.dtype == np.float32
    assert actual.shape == (1, embedder.embedding_dim)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    checkpoint.unlink()

    saved = embedder.save_to_disk(tmp_path / "simclr")
    restored = SimCLREmbedder.load_from_disk(saved)
    assert isinstance(restored, SerializableImageEmbedder)
    assert restored.batch_size == 1
    assert restored.variant == "resnet50-1x"
    assert restored.device == "cpu"
    np.testing.assert_array_equal(restored.embed(image[:, :, 0], dims="HW"), actual)
    restored.normalize = True
    batch = restored.embed([image, image])
    assert batch.shape == (2, 2048)
    np.testing.assert_allclose(np.linalg.norm(batch, axis=1), 1.0, atol=1e-5)

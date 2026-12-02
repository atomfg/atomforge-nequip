"""Host-side tests of the spec, the definitions and the resource translation."""

import pytest
from atomforge_core.model.weights import LocalWeights
from atomforge_core.resources.resource_models import ResolvedResources
from pydantic import ValidationError

from atomforge_nequip.definitions import (
    MODELS,
    NequIPResourceCapabilities,
    nequip_variant_info,
)
from atomforge_nequip.resources import torch_device
from atomforge_nequip.spec import NequIP


def test_one_variant_per_published_model():
    names = [variant.variant_id for variant in NequIP.variants()]
    assert names == [f"nequip/{name}" for name in MODELS]


def test_every_variant_has_its_own_package():
    infos = [nequip_variant_info(variant) for variant in NequIP.variants()]
    assert len({info.checkpoint for info in infos}) == len(MODELS)


def test_pins_are_sha256():
    for published in MODELS.values():
        assert len(published.sha256) == 64
        int(published.sha256, 16)


def test_compile_is_a_setting_not_a_variant():
    assert "compile" in NequIP.setting_fields()
    assert NequIP.variant_fields() == ("model",)
    assert (
        NequIP(compile="eager").variant_id == NequIP(compile="aotinductor").variant_id
    )
    assert (
        NequIP(compile="eager").scientific_payload()
        != NequIP(compile="aotinductor").scientific_payload()
    )


@pytest.fixture
def package(tmp_path):
    path = tmp_path / "model.nequip.zip"
    path.write_bytes(b"not a real package")
    return LocalWeights(path)


def test_local_weights_bring_model_to_none(package):
    spec = NequIP(weights=package)
    assert spec.model is None
    assert spec.variant_id == f"nequip/default+local:{package.short_sha256}"


def test_model_with_local_weights_is_ignored_with_a_warning(package):
    with pytest.warns(UserWarning, match="ignored"):
        spec = NequIP(model="NequIP-OAM-L-0.1", weights=package)
    assert spec.model is None


def test_neither_model_nor_weights_is_rejected():
    with pytest.raises(ValidationError, match="model, or local weights"):
        NequIP(model=None)


@pytest.mark.parametrize(
    ("accelerator", "expected"), [("cpu", "cpu"), ("cuda", "cuda"), (None, "cpu")]
)
def test_torch_device(accelerator, expected):
    resolved = ResolvedResources(accelerator=accelerator, precision="f32")
    assert torch_device(resolved) == expected


def test_every_declared_accelerator_has_a_translation():
    for accelerator, precision in NequIPResourceCapabilities.pairs():
        torch_device(ResolvedResources(accelerator=accelerator, precision=precision))


def test_undeclared_accelerator_is_rejected():
    with pytest.raises(ValueError, match="mps"):
        torch_device(ResolvedResources(accelerator="mps", precision="f32"))

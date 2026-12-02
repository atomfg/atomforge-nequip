"""The atomforge-testing contracts for the nequip kind.

    uv run pytest                            # wiring
    uv run pytest --atomforge-environment    # + the model environment resolves
    uv run pytest --atomforge-runtime        # + runs the model

The case's spec is NequIP-OAM-S-0.1 (the smallest package, 3 MB), compiled
with AOTInductor. A second class runs it eagerly. --atomforge-all-variants
runs all seven models (about 650 MB of packages, and one compile each).
"""

import shutil
from pathlib import Path

from atomforge_core.model.weights import LocalWeights
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_testing import ModelManifestCase, ModelPluginContract

from atomforge_nequip.cache import fetch_package
from atomforge_nequip.definitions import MODELS
from atomforge_nequip.manifest import nequip_manifest

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def compiled_spec(model_cls):
    return model_cls(model="NequIP-OAM-S-0.1", compile="aotinductor")


def eager_spec(model_cls):
    return model_cls(model="NequIP-OAM-S-0.1", compile="eager")


def nequip_local_weights(spec, directory: Path) -> LocalWeights:
    # The variant's own published package, from the plugin's cache (urllib
    # and filelock only, so it runs in the test process).
    published = MODELS[spec.model]
    path = directory / f"{spec.model}.nequip.zip"
    shutil.copyfile(fetch_package(published.url, published.sha256), path)
    return LocalWeights(path)


def case(spec_factory) -> ModelManifestCase:
    return ModelManifestCase(
        manifest=nequip_manifest,
        entry_point_name="nequip",
        entry_point_package="atomforge-nequip",
        pyproject_path=PYPROJECT,
        expected_entry_point_target="atomforge_nequip.manifest:nequip_manifest",
        model_spec_factory=spec_factory,
        runtime_exec_resources=ExecutionResources(accelerator="cpu", precision="f32"),
        local_weights_factory=nequip_local_weights,
    )


class TestNequIPCompiled(ModelPluginContract):
    manifest_case = case(compiled_spec)


class TestNequIPEager(ModelPluginContract):
    manifest_case = case(eager_spec)

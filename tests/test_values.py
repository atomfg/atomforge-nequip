"""atomforge's numbers against nequip's own, computed outside atomforge by
nequip_values.py, for every model and both compile settings. Also checks the
pinned package hashes against the files nequip.net served, and that compiled
and eager agree.

Runs every model, so it downloads all seven packages (about 650 MB) and
compiles each once (minutes per model on CPU, cached afterwards).

    uv run pytest --atomforge-runtime tests/test_values.py
"""

import json
from pathlib import Path

import numpy as np
import pytest
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_nequip.definitions import MODELS
from atomforge_nequip.spec import NequIP

VALUES = json.loads((Path(__file__).parent / "nequip_values.json").read_text())
CPU_F32 = ExecutionResources(accelerator="cpu", precision="f32", strict=True)

# Same package, same compile mode, same device, float32: what remains is
# float32 rounding.
ENERGY_PER_ATOM = 1e-5  # eV
FORCES = 1e-4  # eV/Å
STRESS = 1e-5  # eV/Å³
# Compiled against eager: AOTInductor reorders float32 arithmetic.
ENERGY_PER_ATOM_MODES = 1e-4
FORCES_MODES = 1e-3


def structure(name: str) -> StructureData:
    return StructureData(**VALUES["structures"][name])


def single_point(backend, spec: NequIP, name: str):
    from atomforge_builtins.task.single_point import SinglePoint

    s = structure(name)
    properties = {Property.ENERGY, Property.FORCES}
    if all(s.pbc):
        properties.add(Property.STRESS)
    task = SinglePoint(structure=s, properties=frozenset(properties))
    return backend.execute(task, model=spec, exec_resources=CPU_F32)


def voigt(stress) -> list[float]:
    s = np.asarray(stress)
    return [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]]


def test_pins_match_the_packages_nequip_net_served():
    for name, published in MODELS.items():
        assert VALUES["models"][name]["package_sha256"] == published.sha256


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize("mode", ["eager", "aotinductor"])
@pytest.mark.parametrize("model", list(MODELS))
def test_matches_nequip(atomforge_backend, model, mode):
    spec = NequIP(model=model, compile=mode)
    for name, expected in VALUES["models"][model][mode].items():
        result = single_point(atomforge_backend, spec, name)
        n_atoms = len(result.forces)
        assert abs(result.energy - expected["energy"]) / n_atoms <= ENERGY_PER_ATOM
        np.testing.assert_allclose(
            np.asarray(result.forces), expected["forces"], rtol=0, atol=FORCES
        )
        if "stress" in expected:
            np.testing.assert_allclose(
                voigt(result.stress), expected["stress"], rtol=0, atol=STRESS
            )


@pytest.mark.parametrize("model", list(MODELS))
def test_compiled_and_eager_agree(model):
    values = VALUES["models"][model]
    for name, eager in values["eager"].items():
        compiled = values["aotinductor"][name]
        n_atoms = len(eager["forces"])
        assert (
            abs(compiled["energy"] - eager["energy"]) / n_atoms <= ENERGY_PER_ATOM_MODES
        )
        np.testing.assert_allclose(
            compiled["forces"], eager["forces"], rtol=0, atol=FORCES_MODES
        )

"""atomforge's numbers against nequip's own, computed outside atomforge by
nequip_values.py, for every model and both compile settings. Also checks the
pinned package hashes against the files nequip.net served, and that compiled
and eager agree.

Compiled models are compared with nequip's eager values. A compiled model's
float32 kernels depend on the CPU it was compiled for (the arm64 Mac that
recorded the values and CI's x86 runners differ by about 1e-5 eV/atom), so
compiled values recorded on one machine are not a same-mode reference for
another.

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
# Compiled against eager: AOTInductor reorders float32 arithmetic, differently
# for each CPU it compiles for.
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
    if mode == "eager":
        energy_per_atom, forces = ENERGY_PER_ATOM, FORCES
    else:
        energy_per_atom, forces = ENERGY_PER_ATOM_MODES, FORCES_MODES
    for name, expected in VALUES["models"][model]["eager"].items():
        result = single_point(atomforge_backend, spec, name)
        n_atoms = len(result.forces)
        assert abs(result.energy - expected["energy"]) / n_atoms <= energy_per_atom
        np.testing.assert_allclose(
            np.asarray(result.forces), expected["forces"], rtol=0, atol=forces
        )
        if "stress" in expected:
            np.testing.assert_allclose(
                voigt(result.stress), expected["stress"], rtol=0, atol=STRESS
            )


@pytest.mark.atomforge_runtime
def test_compile_example_does_not_change_the_numbers(atomforge_backend):
    """The compile example sets only the shapes nequip-compile traces with.
    NequIP-OAM-S, whose package example compiles in little memory."""
    model = "NequIP-OAM-S-0.1"
    results = {
        example: [
            single_point(
                atomforge_backend,
                NequIP(model=model, compile_example=example),
                name,
            )
            for name in VALUES["structures"]
        ]
        for example in ("small", "package")
    }
    for small, package in zip(results["small"], results["package"], strict=True):
        n_atoms = len(small.forces)
        assert abs(small.energy - package.energy) / n_atoms <= ENERGY_PER_ATOM
        np.testing.assert_allclose(small.forces, package.forces, rtol=0, atol=FORCES)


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

from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import DependencySummary, EnvironmentFactory

from atomforge_nequip.spec import NequIP

# nequip-allegro brings nequip; both are listed so that the versions in
# provenance and the cache key are pinned explicitly. numpy is listed because
# ModelResult holds numpy arrays. filelock guards the plugin's cache (torch
# brings it too, but the worker imports it directly). AOTInductor on CPU needs
# a C++ compiler on the machine.
TESTED_REQUIREMENTS = (
    "nequip==0.19.2",
    "nequip-allegro==0.8.3",
    "torch==2.15.0",
    "numpy==2.5.4",
    "ase==3.30.0",
    "filelock==4.3.2",
)
LATEST_REQUIREMENTS = (
    "nequip>=0.19.2",
    "nequip-allegro>=0.8.3",
    "torch>=2.15.0",
    "numpy>=2.5.4",
    "ase>=3.30.0",
    "filelock>=4.3.2",
)

# Matbench Discovery evaluated the models on Python 3.14. The cap on latest:
# torch 2.15 has no wheels for CPython 3.15.
TESTED_PYTHON = "==3.14.*"
LATEST_PYTHON = ">=3.12,<3.15"

ENVIRONMENT_PROFILES = {
    "tested": EnvironmentSpec(
        name="nequip", python=TESTED_PYTHON, requirements=TESTED_REQUIREMENTS
    ),
    "latest": EnvironmentSpec(
        name="nequip", python=LATEST_PYTHON, requirements=LATEST_REQUIREMENTS
    ),
}


class NequIPEnvironmentFactory(EnvironmentFactory[NequIP]):
    dependency_summary = DependencySummary(
        possible_requirements=TESTED_REQUIREMENTS + LATEST_REQUIREMENTS,
        possible_python=(TESTED_PYTHON, LATEST_PYTHON),
    )

    def build(self, spec: NequIP) -> EnvironmentSpec:
        return ENVIRONMENT_PROFILES[spec.environment_profile]

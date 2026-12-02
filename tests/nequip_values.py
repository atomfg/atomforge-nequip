"""Values from nequip itself, outside atomforge, for test_values.py.

For every nequip.net model the plugin offers, loads the package through
nequip's own nequip.net route (not the plugin's pinned URL), evaluates fixed
structures with nequip's ASE calculator eagerly and compiled with
nequip-compile (AOTInductor, CPU), and writes energy, forces and stress, the
structures, the package hashes and the versions to nequip_values.json.

Run with the tested pins, outside the plugin's environment:

    uv run --isolated --no-project --python 3.14 \
        --with nequip==0.19.2 --with nequip-allegro==0.8.3 \
        --with torch==2.15.0 --with numpy==2.5.4 --with ase==3.30.0 \
        python tests/nequip_values.py
"""

import hashlib
import json
import subprocess
import sys
import tempfile
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, molecule

HERE = Path(__file__).parent
MODELS = [
    "NequIP-OAM-XL-0.1",
    "NequIP-OAM-L-0.1",
    "NequIP-OAM-M-0.1",
    "NequIP-OAM-S-0.1",
    "NequIP-MP-L-0.1",
    "Allegro-OAM-L-0.1",
    "Allegro-MP-L-0.1",
]


def structures() -> dict[str, Atoms]:
    rng = np.random.default_rng(7)
    si = bulk("Si", "diamond", a=5.43, cubic=True)
    si.positions += rng.normal(0, 0.05, si.positions.shape)
    mgo = bulk("MgO", "rocksalt", a=4.21, cubic=True)
    mgo.positions += rng.normal(0, 0.05, mgo.positions.shape)
    mgo.cell[0, 1] = 0.1  # a non-orthogonal cell
    water = molecule("H2O")
    water.center(vacuum=8.0)
    water.pbc = False
    return {"Si-rattled": si, "MgO-rattled": mgo, "H2O": water}


def nequip_net_id(name: str) -> str:
    stem, model_version = name.rsplit("-", 1)
    return f"mir-group/{stem}:{model_version}"


def evaluate(calc, atoms_by_name):
    out = {}
    for name, atoms in atoms_by_name.items():
        atoms = atoms.copy()
        atoms.calc = calc
        entry = {
            "energy": float(atoms.get_potential_energy()),
            "forces": atoms.get_forces().tolist(),
        }
        if atoms.pbc.all():
            entry["stress"] = atoms.get_stress().tolist()
        out[name] = entry
    return out


def main() -> None:
    warnings.simplefilter("ignore")
    from nequip.integrations.ase import NequIPCalculator
    from nequip.utils import model_repository
    from nequip.utils.model_cache import (
        _compute_cache_key,
        _get_model_path,
        get_cache_dir,
    )

    atoms_by_name = structures()
    result = {
        "versions": {
            p: version(p) for p in ("nequip", "nequip-allegro", "torch", "numpy", "ase")
        },
        "structures": {
            name: {
                "numbers": atoms.numbers.tolist(),
                "positions": atoms.positions.tolist(),
                "cell": atoms.cell.array.tolist(),
                "pbc": atoms.pbc.tolist(),
            }
            for name, atoms in atoms_by_name.items()
        },
        "models": {},
    }
    for name in MODELS:
        model_id = nequip_net_id(name)
        print(name, file=sys.stderr)
        eager = NequIPCalculator._from_saved_model(
            f"nequip.net:{model_id}", device="cpu"
        )
        with model_repository.NequIPNetAPIClient() as client:
            url = client.get_model_download_info(model_id).artifact.download_url
        package = _get_model_path(get_cache_dir(), _compute_cache_key(model_id, url))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "model.nequip.pt2"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "nequip.scripts.compile",
                    str(package),
                    str(output),
                    "--mode",
                    "aotinductor",
                    "--device",
                    "cpu",
                    "--target",
                    "ase",
                ],
                check=True,
                capture_output=True,
            )
            compiled = NequIPCalculator.from_compiled_model(str(output), device="cpu")
            result["models"][name] = {
                "package_sha256": hashlib.sha256(package.read_bytes()).hexdigest(),
                "eager": evaluate(eager, atoms_by_name),
                "aotinductor": evaluate(compiled, atoms_by_name),
            }
    (HERE / "nequip_values.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

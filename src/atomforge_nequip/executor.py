from contextlib import contextmanager
from pathlib import Path

from atomforge_core.model.executor import ModelExecutor
from atomforge_core.model.result import ModelResult
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData

from atomforge_nequip.cache import ensure_compiled, fetch_package, fetch_unpinned
from atomforge_nequip.definitions import MODELS
from atomforge_nequip.resources import torch_device
from atomforge_nequip.spec import NequIP

# The options passed to nequip-compile. They are part of the cache key. No
# modifiers (accelerated kernels) yet.
COMPILE_OPTIONS = {"mode": "aotinductor", "target": "ase", "modifiers": ()}

# The small compile example: a rattled 8-atom diamond cell, with every atom of
# type 0, so it fits any package whatever its type names (the compiled ASE
# model reads atom types, not chemical symbols). Its edges come from a fixed
# cutoff: the example only sets the shapes nequip-compile traces with, and the
# compiled model accepts any number of atoms and edges. Change the version
# when the example changes; it is part of the cache key.
SMALL_EXAMPLE = {"version": 1, "atoms": 8, "cutoff": 5.0}


class NequIPExecutor(ModelExecutor[NequIP]):
    """Loads the package (downloaded and checked against its pinned hash, or
    the local weights, whose hash atomforge has checked), then either loads
    the compiled model from the cache, compiling it on a miss, or builds the
    model eagerly."""

    def __init__(self, spec: NequIP, resolved_resources: ResolvedResources) -> None:
        super().__init__(spec, resolved_resources)
        import torch
        from nequip.integrations.ase import NequIPCalculator

        self._torch = torch
        self.device = torch_device(resolved_resources)
        package, package_sha256 = self._package(spec)

        if spec.compile == "eager":
            # A private method: nequip documents only compiled models for
            # inference, but this is how its own tools build an eager model.
            self._calc = NequIPCalculator._from_saved_model(
                str(package), device=self.device
            )
        else:
            inputs = self._compile_inputs(package_sha256, spec.compile_example)
            compiled = ensure_compiled(
                inputs,
                lambda path: self._compile(package, path, spec.compile_example),
            )
            self._calc = NequIPCalculator.from_compiled_model(
                str(compiled), device=self.device
            )

        # Loading sets nequip's global state, including torch's default dtype
        # (float64). Read it now and set it around each compute, so that other
        # sessions in the same worker do not change it under this one.
        self._default_dtype = torch.get_default_dtype()

    @staticmethod
    def _package(spec: NequIP) -> tuple[Path, str]:
        """The package and its sha256. ``tested`` downloads the pinned file
        and checks its hash; ``latest`` takes the file nequip.net currently
        gives for the model ID, unchecked, so that a re-upload shows up as a
        failing reference."""
        if spec.weights is not None:
            return spec.weights.path, spec.weights.sha256
        published = MODELS[spec.model]
        if spec.environment_profile == "latest":
            from nequip.utils.model_repository import NequIPNetAPIClient

            with NequIPNetAPIClient(user_agent="atomforge-nequip") as client:
                info = client.get_model_download_info(published.nequip_net_id)
            return fetch_unpinned(info.artifact.download_url)
        return fetch_package(published.url, published.sha256), published.sha256

    def _compile_inputs(self, package_sha256: str, example: str) -> dict:
        """Everything that determines the compiled file."""
        import platform
        import sys
        from importlib.metadata import version

        torch = self._torch
        inputs = {
            "package_sha256": package_sha256,
            "nequip": version("nequip"),
            "nequip-allegro": version("nequip-allegro"),
            "torch": torch.__version__,
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "system": platform.system(),
            "machine": platform.machine(),
            # The vector instruction set inductor compiles for (AVX2, AVX512,
            # ...), which differs between nodes of the same architecture.
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "device": self.device,
            "example": SMALL_EXAMPLE if example == "small" else "package",
            **{
                key: list(value) if isinstance(value, tuple) else value
                for key, value in COMPILE_OPTIONS.items()
            },
        }
        if self.device == "cuda":
            major, minor = torch.cuda.get_device_capability()
            inputs["cuda_capability"] = f"{major}.{minor}"
            inputs["cuda"] = torch.version.cuda
        return inputs

    def _compile(self, package: Path, output: Path, example: str) -> None:
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            command = self._compile_command(package, output)
            if example == "small":
                data = Path(directory) / "example.pt"
                _write_small_example(data)
                command += ["--data-path", str(data)]
            process = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
        if process.returncode != 0:
            raise RuntimeError(
                "nequip-compile failed (use compile='eager' to run the model "
                f"uncompiled):\n{process.stderr[-4000:]}"
            )

    def _compile_command(self, package: Path, output: Path) -> list[str]:
        import sys

        return [
            sys.executable,
            "-m",
            "nequip.scripts.compile",
            str(package),
            str(output),
            "--mode",
            COMPILE_OPTIONS["mode"],
            "--device",
            self.device,
            "--target",
            COMPILE_OPTIONS["target"],
        ]

    @contextmanager
    def _model_state(self):
        torch = self._torch
        dtype = torch.get_default_dtype()
        matmul = torch.get_float32_matmul_precision()
        torch.set_default_dtype(self._default_dtype)
        # Strict float32: no TF32 in matrix multiplication.
        torch.set_float32_matmul_precision("highest")
        try:
            yield
        finally:
            torch.set_default_dtype(dtype)
            torch.set_float32_matmul_precision(matmul)

    def compute(
        self, structure: StructureData, properties: frozenset[Property]
    ) -> ModelResult:
        import numpy as np
        from ase import Atoms

        if Property.STRESS in properties and not all(structure.pbc):
            raise ValueError(
                "stress needs a structure periodic in all three directions"
            )

        atoms = Atoms(**structure.to_ase_dict())
        atoms.calc = self._calc
        energy = forces = stress = None
        with self._model_state():
            if Property.ENERGY in properties:
                energy = float(atoms.get_potential_energy())
            if Property.FORCES in properties:
                forces = np.array(atoms.get_forces(), dtype=np.float64)
            if Property.STRESS in properties:
                # ASE's Voigt order: xx, yy, zz, yz, xz, xy.
                s = atoms.get_stress()
                stress = np.array(
                    [
                        [s[0], s[5], s[4]],
                        [s[5], s[1], s[3]],
                        [s[4], s[3], s[2]],
                    ],
                    dtype=np.float64,
                )
        return ModelResult(energy=energy, forces=forces, stress=stress)


def _write_small_example(path: Path) -> None:
    """Writes the small compile example where nequip-compile's --data-path
    reads it: a TorchScript module whose buffers are the data fields."""
    import torch
    from ase.build import bulk
    from nequip.data import compute_neighborlist_, from_ase

    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    assert len(atoms) == SMALL_EXAMPLE["atoms"]
    atoms.rattle(0.05, seed=SMALL_EXAMPLE["version"])
    data = compute_neighborlist_(from_ase(atoms), r_max=SMALL_EXAMPLE["cutoff"])
    fields = {
        key: data[key].to(torch.float64) if data[key].is_floating_point() else data[key]
        for key in ("pos", "cell", "pbc", "edge_index", "edge_cell_shift")
    }
    n = len(atoms)
    fields["atom_types"] = torch.zeros(n, dtype=torch.int64)
    fields["batch"] = torch.zeros(n, dtype=torch.int64)
    fields["num_atoms"] = torch.tensor([n], dtype=torch.int64)

    class Example(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for key, value in fields.items():
                self.register_buffer(key, value)

    torch.jit.save(torch.jit.script(Example()), str(path))

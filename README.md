# atomforge-nequip

atomforge model plugin for the NequIP and Allegro interatomic potentials
published on [nequip.net](https://www.nequip.net/models). It returns energy,
forces and stress, running each model compiled with AOTInductor (the route
nequip documents for inference) or eagerly.

```python
from atomforge_nequip.spec import NequIP

NequIP(model="NequIP-OAM-L-0.1")                   # compiled (default)
NequIP(model="Allegro-OAM-L-0.1", compile="eager")
```

## Spec

| Field | Role | Values |
|---|---|---|
| `model` | Variant | `NequIP-OAM-XL-0.1`, `NequIP-OAM-L-0.1` (default), `NequIP-OAM-M-0.1`, `NequIP-OAM-S-0.1`, `NequIP-MP-L-0.1`, `Allegro-OAM-L-0.1`, `Allegro-MP-L-0.1`; `None` with local weights |
| `compile` | Setting | `"aotinductor"` (default), `"eager"` |
| `compile_example` | Setting | `"small"` (default), `"package"`; `None` with `compile="eager"` |
| `weights` | local weights | a `.nequip.zip` package, e.g. a fine-tuned model |

`model` names the nequip.net model `mir-group/<name>:<version>`. With local
weights the package holds the whole model, so `model` is `None` (a value
given with weights is ignored, with a warning).

## Compiled models and the cache

With `compile="aotinductor"` the first use of a model on a machine runs
`nequip-compile --mode aotinductor --target ase` in the worker and caches
the result; later workers load it in under a second. Compiling takes about a
minute on CPU for the L models, more for XL, and needs a C++ compiler on the
machine. The compiled file is specific to its machine, so the cache key is
the hash of everything that determines it: the package's sha256, the nequip,
nequip-allegro, torch and Python versions, the operating system, CPU
architecture and vector instruction set, the device (and on CUDA its compute
capability and CUDA version), the compile example and the compile options.
If compiling fails,
the call fails with nequip-compile's error; it never falls back to eager by
itself.

`nequip-compile` traces the model with an example structure. By default
(`compile_example="small"`) the plugin passes an 8-atom diamond cell with
every atom of type 0, which fits any package. `compile_example="package"`
uses the training frame stored in the package, which is what
`nequip-compile` does without `--data-path`. Both give a model that accepts
any number of atoms, and on the same machine their results are identical.
The package example costs far more memory to trace: compiling Allegro-MP-L
on CPU peaked at 17 GB with it and 1.8 GB with the small example (134 s
against 13 s, on an Apple M-series Mac).

`compile="eager"` builds the model from the package on every worker start
(18 s for NequIP-OAM-L, 75 s for XL on an Apple M5 Pro), through
`NequIPCalculator._from_saved_model`, a private method of nequip.

The cache is `~/.atomforge/cache/nequip/`, or `$ATOMFORGE_NEQUIP_CACHE_DIR`:

- `packages/<sha256>.nequip.zip`: the published packages, downloaded from
  their versioned Zenodo records. In the `tested` profile each is checked
  against the hash pinned in `definitions.py`.
- `urls/`: under `latest`, which hash each download URL gave.
- `compiled/<key>.nequip.pt2`, with `<key>.nequip.json` listing the inputs
  of the key.

Entries are written under a lock and renamed into place, so parallel workers
download and compile once. Nothing is removed automatically; delete the
folder to clear it.

## Layout

```
src/atomforge_nequip/
    definitions.py   published models (URLs, hashes), properties, resources, metadata
    spec.py          the NequIP spec
    environment.py   worker environment profiles
    cache.py         package download and compile cache
    executor.py      loads, compiles and runs the model (the only module that imports nequip)
    resources.py     atomforge accelerator -> torch device
    manifest.py      the entry point's ModelManifest
tests/
    test_contracts.py   atomforge-testing contracts, compiled and eager
    test_spec.py        spec, definitions, resources (host)
    test_cache.py       cache keys, compile once, concurrency, hash check (host)
    test_values.py      atomforge against nequip's own numbers (runtime)
    nequip_values.py    computes nequip_values.json outside atomforge
```

## Run the tests

```bash
uv run pytest                                          # wiring and host tests
uv run pytest --atomforge-environment                  # + worker environments resolve
uv run pytest --atomforge-runtime                      # + runs NequIP-OAM-S
uv run pytest --atomforge-runtime --atomforge-all-variants   # all seven models
```

The contracts run NequIP-OAM-S-0.1 (3 MB). `test_values.py` and
`--atomforge-all-variants` run all seven models: about 650 MB of packages
and one compile per model.

## Model notes

- **Package.** `nequip` 0.19.2 and `nequip-allegro` 0.8.3 (the Allegro
  models need both), torch 2.15.0, Python 3.14 in `tested` (the Python that
  Matbench Discovery used). `latest` is capped below 3.15 because torch 2.15
  has no cp315 wheels.
- **Weights.** The seven models nequip.net lists (all version 0.1, checked
  2026-12-02). nequip.net resolves each ID to a file in a versioned Zenodo
  record: [10.5281/zenodo.18775904](https://doi.org/10.5281/zenodo.18775904)
  (NequIP) and [10.5281/zenodo.16980200](https://doi.org/10.5281/zenodo.16980200)
  (Allegro). In the `tested` profile the plugin downloads those files
  directly and checks each against its pinned sha256, without contacting
  nequip.net. In `latest` it asks nequip.net for the model ID's current file
  and takes it unchecked, so a re-upload shows up as a failing reference.
  `test_values.py` checks the pins against the files nequip.net serves. Five of the models are on Matbench
  Discovery (`nequip-oam-xl-0.1`, `nequip-oam-l-0.1`, `allegro-oam-l-0.1`,
  `nequip-mp-l-0.1`, `allegro-mp-l-0.1`), with these packages as their
  `checkpoint_url`.
- **Training data.** From the nequip.net model pages: the OAM models are
  pretrained on OMat24 and fine-tuned on sAlex and MPtrj; the MP models are
  trained on MPtrj only (the Matbench-compliant models, which their authors
  do not recommend for production). The pages state no level of theory; the
  three datasets are PBE and PBE+U.
- **Elements.** All seven packages have the same 89 types: H to Bi and Ac to
  Pu (not Po, At, Rn, Fr, Ra), declared per variant.
- **Outputs.** nequip's ASE calculator returns energy, forces and stress in
  eV, eV/Å and eV/Å³ with ASE's sign convention, stress in ASE's Voigt order
  (converted to 3×3). Stress for a structure not periodic in all three
  directions is an error.
- **Physics.** Forces and stress are derivatives of the predicted energy
  (nequip's `ForceStressOutput`), so forces are conservative. NequIP and
  Allegro are E(3)-equivariant by construction
  ([NequIP](https://doi.org/10.1038/s41467-022-29939-5),
  [Allegro](https://doi.org/10.1038/s41467-023-36329-y)).
- **Resources.** CPU and CUDA: AOTInductor compiles for no other device, and
  the eager mode is not tested on MPS. CUDA is declared from nequip's
  support for it; the plugin has not yet run on an NVIDIA GPU. Precision is
  f32 only: the packages store `model_dtype` float32, and the compiled
  artifact fixes it. TF32 stays off (float32 matmul precision `highest`).
- **Global state.** Loading a model initializes nequip's global state once
  per process: torch's default dtype becomes float64, random seeds are set,
  and on CUDA TF32 is switched off. The executor reads the default dtype
  after loading and sets it, and the float32 matmul precision, around each
  compute.
- **Files outside the environment.** The plugin's cache (above). The plugin
  does not use nequip's own cache (`~/.nequip/model_cache`); the tests'
  `nequip_values.py` does, as it loads through nequip.net. Inductor writes
  its build files under the system temporary directory.
- **Accelerated kernels.** The model pages describe optional compile-time
  modifiers that swap in faster kernels on CUDA (`enable_OpenEquivariance`,
  `enable_CuEquivarianceContracter`, `enable_TritonContracter`). The plugin
  does not use them yet.

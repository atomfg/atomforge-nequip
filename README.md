# atomforge-nequip

atomforge model plugin for the NequIP and Allegro interatomic potentials
published on [nequip.net](https://www.nequip.net/models). It runs each model
compiled with AOTInductor (the route nequip documents for inference) or
eagerly.

```python
from atomforge_nequip import NequIP

NequIP(model="NequIP-OAM-L-0.1")                   # compiled (default)
NequIP(model="Allegro-OAM-L-0.1", compile="eager")
```

Model kind: `nequip`.

Properties:

- energy
- forces
- stress (structures periodic in all three directions)

Resources:

- cpu: f32
- cuda: f32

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

The [model notes](https://github.com/atomfg/atomforge-nequip/blob/main/model_notes.md)
give the evidence behind each declaration: the packages and their pins, the
weights, training data, elements, outputs, physics, resources, global state,
files outside the environment and the accelerated kernels not used.

## Licences

This plugin is licensed under the Apache License 2.0 (see `LICENSE`). It does
not include the model's code or weights: the worker environment installs the
model's packages, and the plugin downloads the model packages, each under its
own terms.

- Code: [nequip](https://github.com/mir-group/nequip) and
  [nequip-allegro](https://github.com/mir-group/allegro) are under the MIT
  License ([nequip](https://github.com/mir-group/nequip/blob/main/LICENSE),
  [allegro](https://github.com/mir-group/allegro/blob/main/LICENSE)).
- Weights: each model on nequip.net carries its own licence, shown on its
  model page and in the Zenodo record its file comes from. All seven models
  the plugin offers are under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (nequip.net and
  the Zenodo records
  [10.5281/zenodo.18775904](https://doi.org/10.5281/zenodo.18775904) and
  [10.5281/zenodo.16980200](https://doi.org/10.5281/zenodo.16980200), checked
  2026-12-09), which requires attribution: cite the Zenodo record and the
  [NequIP](https://doi.org/10.1038/s41467-022-29939-5) or
  [Allegro](https://doi.org/10.1038/s41467-023-36329-y) paper. A local
  package (`weights`) is under whatever terms its source sets.

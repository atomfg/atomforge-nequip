# atomforge-nequip: model notes

What the plugin's declarations rest on, with the evidence for each. The
user-facing summary is in the [README](README.md).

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
- **Files outside the environment.** The plugin's cache (the README's "Compiled models and the cache"). The plugin
  does not use nequip's own cache (`~/.nequip/model_cache`); the tests'
  `nequip_values.py` does, as it loads through nequip.net. Inductor writes
  its build files under the system temporary directory.
- **Accelerated kernels.** The model pages describe optional compile-time
  modifiers that swap in faster kernels on CUDA (`enable_OpenEquivariance`,
  `enable_CuEquivarianceContracter`, `enable_TritonContracter`). The plugin
  does not use them yet.

# Open questions

- **CI index.** The reusable workflow resolves worker environments with the
  CPU-only torch index first (`UV_INDEX`). That index mirrors `torchmetrics`
  only at 1.0.3 and `lightning` with old versions, and uv takes a package from
  the first index that has it, so nequip (which needs `torchmetrics>=1.6`,
  `lightning>=2.6`) does not resolve there. Locally, against PyPI, it does.
  Options: an index-strategy input in atomforge's `plugin-tests.yml`
  (`UV_INDEX_STRATEGY=unsafe-best-match`), or `torch-index: ""` in this
  plugin's workflow (PyPI's Linux torch, several GB with CUDA).
- **Compiled vs eager references.** References are named per variant, so the
  compiled and eager contract classes share them; they were recorded by the
  compiled class. The eager class passes against them, which is itself a
  check that the two agree within the reference tolerance.
- **CUDA** is declared but has not run. The first CUDA run also compiles for
  the GPU, and should be the start of the GPU measurement (eager, compiled,
  compiled with the accelerated-kernel modifiers).
- **Compile modifiers** (`enable_OpenEquivariance`,
  `enable_CuEquivarianceContracter`, `enable_TritonContracter`) are not used.
  Whether to expose them as a Setting is decided with the GPU measurement.
- **Cache growth.** Nothing removes old compiled models (e.g. after a torch
  upgrade). A cleanup command could come with the env lock record work.

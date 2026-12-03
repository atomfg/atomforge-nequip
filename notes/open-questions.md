# Open questions

- **CI index (settled).** The reusable workflow resolves worker environments
  with the CPU-only torch index first (`UV_INDEX`). That index mirrors
  `torchmetrics` only at 1.0.3, and with uv's default `first-index` strategy
  nequip (which needs `torchmetrics>=1.6`) did not resolve in CI. The plugin's
  workflow now sets `index-strategy: unsafe-best-match` (a new input of
  atomforge's `plugin-tests.yml`); torch still resolves to the `+cpu` build.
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
- **Compile memory (settled).** CI's first full runtime run ran out of memory
  compiling Allegro-MP-L (a 12 GB allocation in Allegro's contraction while
  tracing the package's 120-atom example; GitHub's runners for private repos
  have about 7 GB). The plugin now traces with an 8-atom example by default
  (`compile_example`), and `"package"` is tested on NequIP-OAM-S only.
- **Compiled values across machines (settled).** The compiled values in
  `nequip_values.json` were recorded on an arm64 Mac; CI's x86 compile of
  NequIP-OAM-L differed from them by 1.27e-5 eV/atom, above the same-mode
  1e-5. `test_values.py` now compares compiled results with nequip's eager
  values at the compiled-vs-eager tolerance (1e-4 eV/atom, 1e-3 eV/Å).
- **Weights under `latest` (settled, 2026-12-03).** Following the plugin
  skill, `tested` runs the pinned files and `latest` the file nequip.net
  currently resolves the model ID to, unverified. Checked once by hand: for
  NequIP-OAM-S, `latest` resolved to the pinned file and gave the same energy.
  No contract runs the `latest` profile at runtime.
- **filelock** is now listed in both profiles (it came only through torch).

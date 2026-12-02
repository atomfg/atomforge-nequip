"""Translate atomforge's resource names into torch's.

The models run at their stored dtype (float32), so only the device needs a
translation. Plain strings, so this can be tested on the host without torch.
"""

from atomforge_core.resources.resource_models import ResolvedResources

_DEVICES = {"cpu": "cpu", "cuda": "cuda"}


def torch_device(resolved: ResolvedResources) -> str:
    """Name of the torch device, for torch.device(...) and nequip-compile."""
    if resolved.accelerator is None:
        return "cpu"
    try:
        return _DEVICES[resolved.accelerator]
    except KeyError:
        raise ValueError(
            f"Unsupported accelerator for nequip: {resolved.accelerator!r}"
        ) from None

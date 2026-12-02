from typing import Annotated, Literal
from warnings import warn

from atomforge_core.model.spec import ModelSpec, Setting, Variant
from atomforge_core.model.weights import LocalWeights
from pydantic import Field, model_validator

from atomforge_nequip.definitions import model_kind

ModelName = Literal[
    "NequIP-OAM-XL-0.1",
    "NequIP-OAM-L-0.1",
    "NequIP-OAM-M-0.1",
    "NequIP-OAM-S-0.1",
    "NequIP-MP-L-0.1",
    "Allegro-OAM-L-0.1",
    "Allegro-MP-L-0.1",
]


class NequIP(ModelSpec):
    """A NequIP or Allegro model from nequip.net, or a local package."""

    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["nequip"] = model_kind

    model: Annotated[ModelName | None, Variant] = Field(
        default="NequIP-OAM-L-0.1",
        description=(
            "The nequip.net model and version, e.g. NequIP-OAM-L-0.1 for "
            "mir-group/NequIP-OAM-L:0.1. None with local weights, whose "
            "package holds the whole model."
        ),
    )
    compile: Annotated[Literal["aotinductor", "eager"], Setting] = Field(
        default="aotinductor",
        description=(
            "'aotinductor' compiles the model with nequip-compile on first use "
            "on a machine and caches the result (in ~/.atomforge/cache/nequip, "
            "or ATOMFORGE_NEQUIP_CACHE_DIR); 'eager' runs it uncompiled, "
            "through a private method of nequip."
        ),
    )
    weights: LocalWeights | None = Field(
        default=None,
        description=(
            "A local .nequip.zip package (as written by nequip-package), for "
            "example a fine-tuned model. It replaces the published model."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def canonical_model(cls, data):
        """A local package holds the whole model, so ``model`` has no effect
        with local weights: bring it to None, so that the spec has one
        canonical form."""
        if isinstance(data, dict) and data.get("weights") is not None:
            if data.get("model") is not None and "model" in data:
                warn(
                    f"model={data['model']!r} is ignored: the local weights "
                    "hold the whole model."
                )
            data = {**data, "model": None}
        return data

    @model_validator(mode="after")
    def check_model_or_weights(self):
        if self.model is None and self.weights is None:
            raise ValueError("Give a model, or local weights.")
        return self

"""Host-side facts about the NequIP and Allegro models: the published packages
with their pinned URLs and hashes, and what the plugin declares about them.
Imports nothing heavy, so it can be tested without the model's packages."""

from dataclasses import dataclass

from atomforge_core.model.metadata import ModelMetadata, Reference, VariantInfo
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

model_kind = "nequip"


@dataclass(frozen=True)
class PublishedModel:
    """A model package (``.nequip.zip``) published on nequip.net. ``url`` is
    the versioned Zenodo file that nequip.net resolves the ID to, and
    ``sha256`` the hash of that file, recorded when the plugin was written
    (dev/plugin-spikes/nequip/probe_all.py in the atomfg workspace)."""

    nequip_net_id: str
    architecture: str
    url: str
    sha256: str
    doi: str
    training_data: tuple[str, ...]
    parameters: int
    r_max: float


_OAM = ("OMat24", "sAlex", "MPtrj")
_NEQUIP_RECORD = "https://zenodo.org/api/records/18775904/files"
_ALLEGRO_RECORD = "https://zenodo.org/api/records/16980200/files"

# The seven models nequip.net lists, all version 0.1 (checked 2026-12-02).
# Training data and sizes from their nequip.net pages; parameter counts and
# cutoffs from the loaded packages. The OAM models are pretrained on OMat24
# and fine-tuned on sAlex and MPtrj; the MP models are trained on MPtrj only.
MODELS: dict[str, PublishedModel] = {
    "NequIP-OAM-XL-0.1": PublishedModel(
        nequip_net_id="mir-group/NequIP-OAM-XL:0.1",
        architecture="NequIP",
        url=f"{_NEQUIP_RECORD}/NequIP-OAM-XL-0.1.nequip.zip/content",
        sha256="99c3799b28026f1ecf66c413292038a27a0749d4d4d7cd0b3a642f2e68df9e9c",
        doi="10.5281/zenodo.18775904",
        training_data=_OAM,
        parameters=32136296,
        r_max=6.0,
    ),
    "NequIP-OAM-L-0.1": PublishedModel(
        nequip_net_id="mir-group/NequIP-OAM-L:0.1",
        architecture="NequIP",
        url=f"{_NEQUIP_RECORD}/NequIP-OAM-L-0.1.nequip.zip/content",
        sha256="5d01a4fab228abb3cdb6ace0033f93993729956bca6a42234a2a8816825b9a0f",
        doi="10.5281/zenodo.18775904",
        training_data=_OAM,
        parameters=9605688,
        r_max=6.0,
    ),
    "NequIP-OAM-M-0.1": PublishedModel(
        nequip_net_id="mir-group/NequIP-OAM-M:0.1",
        architecture="NequIP",
        url=f"{_NEQUIP_RECORD}/NequIP-OAM-M-0.1.nequip.zip/content",
        sha256="3b528d235a98d6daa582ab17d4bac44aa108659b8a69046ba8f4f51c257fb328",
        doi="10.5281/zenodo.18775904",
        training_data=_OAM,
        parameters=3189672,
        r_max=6.0,
    ),
    "NequIP-OAM-S-0.1": PublishedModel(
        nequip_net_id="mir-group/NequIP-OAM-S:0.1",
        architecture="NequIP",
        url=f"{_NEQUIP_RECORD}/NequIP-OAM-S-0.1.nequip.zip/content",
        sha256="63d4bafd872850a014fd21dedeea416b61173a17750dee0b2b8dd2b126f407aa",
        doi="10.5281/zenodo.18775904",
        training_data=_OAM,
        parameters=616360,
        r_max=4.5,
    ),
    "NequIP-MP-L-0.1": PublishedModel(
        nequip_net_id="mir-group/NequIP-MP-L:0.1",
        architecture="NequIP",
        url=f"{_NEQUIP_RECORD}/NequIP-MP-L-0.1.nequip.zip/content",
        sha256="dfbb68f6fab8d8135fc2be9c1cd92d468fe858254f2454fb891ea0da08dd6592",
        doi="10.5281/zenodo.18775904",
        training_data=("MPtrj",),
        parameters=9605777,
        r_max=6.0,
    ),
    "Allegro-OAM-L-0.1": PublishedModel(
        nequip_net_id="mir-group/Allegro-OAM-L:0.1",
        architecture="Allegro",
        url=f"{_ALLEGRO_RECORD}/Allegro-OAM-L-0.1.nequip.zip/content",
        sha256="3f0d3ca7bb136d4c2ee76278170fcbe756436f037e16c673a86e2c57d271c64e",
        doi="10.5281/zenodo.16980200",
        training_data=_OAM,
        parameters=9723084,
        r_max=7.0,
    ),
    "Allegro-MP-L-0.1": PublishedModel(
        nequip_net_id="mir-group/Allegro-MP-L:0.1",
        architecture="Allegro",
        url=f"{_ALLEGRO_RECORD}/Allegro-MP-L-0.1.nequip.zip/content",
        sha256="ccc412a2e46b70528235067d45baab2bcc8ca48fda85516529de6caa030eeb8b",
        doi="10.5281/zenodo.16980200",
        training_data=("MPtrj",),
        parameters=18706149,
        r_max=6.0,
    ),
}

# The type names of every published package (the same 89 for all seven): H to
# Bi, then Ac to Pu. Po, At, Rn, Fr and Ra are not among them.
ELEMENTS = frozenset(
    (  # noqa: SIM905 (one line per row of the periodic table)
        "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe "
        "Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In "
        "Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf "
        "Ta W Re Os Ir Pt Au Hg Tl Pb Bi Ac Th Pa U Np Pu"
    ).split()
)

# NequIP and Allegro predict the energy; forces and stress are its derivatives
# (nequip's ForceStressOutput), returned by nequip's ASE calculator.
NequIPSupportedProperties = frozenset(
    {Property.ENERGY, Property.FORCES, Property.STRESS}
)

# The published models store model_dtype float32 (from the packages'
# metadata) and the compiled artifact fixes it, so f32 is the only precision.
# AOTInductor compiles for CPU and CUDA only; MPS is left out.
NequIPResourceCapabilities = ResourceCapabilities(
    accelerator=["cpu", "cuda"],
    precision={"cpu": ["f32"], "cuda": ["f32"]},
)

NequIPMetadata = ModelMetadata(
    id=model_kind,
    name="NequIP and Allegro",
    method_family="mlip",
    implementation="nequip",
    description=(
        "E(3)-equivariant interatomic potentials (NequIP, Allegro) published "
        "on nequip.net, run compiled with AOTInductor or eagerly."
    ),
    references=(
        Reference(
            label="NequIP repository",
            url="https://github.com/mir-group/nequip",
            kind="repo",
        ),
        Reference(
            label="Allegro repository",
            url="https://github.com/mir-group/allegro",
            kind="repo",
        ),
        Reference(
            label="Documentation",
            url="https://nequip.readthedocs.io/",
            kind="docs",
        ),
        Reference(
            label="Model repository",
            url="https://www.nequip.net/models",
            kind="homepage",
        ),
        Reference(
            label="NequIP/Allegro foundation potentials",
            url="https://doi.org/10.48550/arXiv.2607.28461",
            kind="paper",
        ),
        Reference(
            label="NequIP",
            url="https://doi.org/10.1038/s41467-022-29939-5",
            kind="paper",
        ),
        Reference(
            label="Allegro",
            url="https://doi.org/10.1038/s41467-023-36329-y",
            kind="paper",
        ),
    ),
)


def nequip_variant_info(spec) -> VariantInfo:
    """Declared facts about each variant. Local weights (``model=None``) are
    the user's own package, about which nothing is known in advance. The
    ``tested`` profile runs the pinned file; ``latest`` whatever nequip.net
    serves for the model ID."""
    if spec.model is None:
        return VariantInfo(description="A local .nequip.zip package.")
    published = MODELS[spec.model]
    return VariantInfo(
        description=f"{published.architecture} model {published.nequip_net_id}.",
        training_data=published.training_data,
        # OMat24, sAlex and MPtrj are PBE and PBE+U calculations.
        level_of_theory="PBE/PBE+U",
        checkpoint=(
            f"{published.url} (doi:{published.doi})"
            if spec.environment_profile == "tested"
            else f"nequip.net:{published.nequip_net_id}, as nequip.net "
            "resolves it at run time"
        ),
        parameters=published.parameters,
        elements=ELEMENTS,
    )

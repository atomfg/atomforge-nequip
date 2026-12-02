from atomforge_core.registry.model_manifest import ModelManifest

nequip_manifest = ModelManifest(
    kind="nequip",
    model_spec="atomforge_nequip.spec:NequIP",
    executor_cls="atomforge_nequip.executor:NequIPExecutor",
    supported_properties="atomforge_nequip.definitions:NequIPSupportedProperties",
    environment_factory_cls="atomforge_nequip.environment:NequIPEnvironmentFactory",
    metadata="atomforge_nequip.definitions:NequIPMetadata",
    resource_capabilities="atomforge_nequip.definitions:NequIPResourceCapabilities",
    distribution=["atomforge_nequip"],
    probe="atomforge_runtime.probes.torch_probe:torch_probe",
    variant_info="atomforge_nequip.definitions:nequip_variant_info",
)

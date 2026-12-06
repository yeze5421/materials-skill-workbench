"""Model adapters; no implicit backend fallback or downloads."""

ADAPTER_VERSION = "1.0.0"


def create_adapter(model, workdir):
    model = dict(model)
    model["type"] = model["type"].lower()
    if model["type"] == "nep" and model["backend"] == "nep_exe":
        from .nep import NEPExecutableAdapter
        return NEPExecutableAdapter(model, workdir)
    if model["type"] == "mace":
        from .mace import MACEAdapter
        return MACEAdapter(model, workdir)
    if model["type"] in ("mace_mp0_ft", "mace_mp0_zeroshot"):
        from .mace_mp0_ft import MACEMP0Adapter
        return MACEMP0Adapter(model, workdir)
    if model["type"] == "custom":
        from .custom import CustomAdapter
        return CustomAdapter(model, workdir)
    from .ase_adapter import ASEAdapter
    return ASEAdapter(model, workdir)

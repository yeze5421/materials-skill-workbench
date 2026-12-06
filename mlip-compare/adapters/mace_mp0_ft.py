"""Locally fine-tuned or zero-shot MACE-MP-0 adapter."""
from .ase_adapter import ASEAdapter


class MACEMP0Adapter(ASEAdapter):
    def __init__(self, model, workdir):
        if model["type"] not in ("mace_mp0_ft", "mace_mp0_zeroshot"):
            raise ValueError("MACEMP0Adapter requires a local MP-0 model")
        super().__init__(model, workdir)

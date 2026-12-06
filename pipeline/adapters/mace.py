"""MACE trained-from-scratch adapter; consumes a local model only."""
from .ase_adapter import ASEAdapter


class MACEAdapter(ASEAdapter):
    def __init__(self, model, workdir):
        if model["type"] != "mace":
            raise ValueError("MACEAdapter requires a mace model")
        super().__init__(model, workdir)

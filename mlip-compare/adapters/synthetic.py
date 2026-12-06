"""Explicitly SYNTHETIC analytic potential for pipeline testing only."""
import json
from pathlib import Path
import numpy as np


class SyntheticHarmonicAdapter:
    def __init__(self, model, workdir):
        if model.get("type") != "custom" or model.get("backend") != "synthetic_harmonic":
            raise ValueError("SYNTHETIC harmonic model requires explicit custom/synthetic_harmonic")
        values = json.loads(Path(model["file"]).read_text(encoding="utf-8"))
        self.k = float(values["spring_constant"])
        self.bias = float(values.get("energy_offset", 0.0))
        if not np.isfinite(self.k) or self.k <= 0 or not np.isfinite(self.bias):
            raise ValueError("SYNTHETIC stiffness must be positive and parameters finite")
        self.backend_versions = {"backend": "SYNTHETIC_harmonic", "version": "1",
                                 "device": "cpu"}

    def predict(self, atoms):
        if not atoms.pbc.all() or atoms.get_volume() <= 0:
            raise ValueError("SYNTHETIC harmonic needs fully periodic positive-volume structures")
        p = np.asarray(atoms.positions, dtype=float)
        if not np.isfinite(p).all():
            raise ValueError("SYNTHETIC input has non-finite positions")
        tensor = self.k * (p.T @ p) / atoms.get_volume()
        s = np.array([tensor[0, 0], tensor[1, 1], tensor[2, 2],
                      tensor[1, 2], tensor[0, 2], tensor[0, 1]])
        return {"energy": float(self.k * np.sum(p * p) / 2 + self.bias),
                "forces": -self.k * p, "stress": s}

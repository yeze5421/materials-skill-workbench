"""Read-only ASE calculators; all outputs use ASE's tensile-positive stress."""
from pathlib import Path
import importlib
import os
import importlib.metadata
import numpy as np


class ASEAdapter:
    def __init__(self, model, workdir):
        self.model = dict(model)
        self.workdir = Path(workdir)
        path = Path(model["file"])
        if not path.is_file():
            raise FileNotFoundError("Model missing: %s" % path)
        backend = model["backend"]
        model_type = model["type"].lower()
        if model_type in ("mace", "mace_mp0_ft", "mace_mp0_zeroshot"):
            if backend != "mace_torch":
                raise ValueError("MACE requires explicitly configured backend=mace_torch")
            # Whole-object checkpoints execute pickle; use only locally trusted models.
            os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
            try:
                import torch
                from mace.calculators import MACECalculator
            except ImportError as exc:
                raise RuntimeError("mace_torch backend requires installed mace-torch, torch and ASE") from exc
            device = model.get("device", "cpu")
            if device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("CUDA was explicitly requested but PyTorch reports no CUDA device")
            self.calculator = MACECalculator(model_paths=str(path), device=device,
                default_dtype=model.get("dtype", "float64"))
            self.backend_versions = {
                "backend": backend, "mace": importlib.metadata.version("mace-torch"),
                "torch": torch.__version__, "device": device,
                "dtype": model.get("dtype", "float64")}
        elif model_type == "nep" and backend == "calorine":
            try:
                from calorine.calculators import CPUNEP
            except ImportError as exc:
                raise RuntimeError("calorine backend requested but calorine is not installed") from exc
            self.calculator = CPUNEP(str(path))
            self.backend_versions = {"backend": backend, "calorine": importlib.metadata.version("calorine"),
                                     "device": "cpu"}
        elif model_type == "nep" and backend == "pynep":
            try:
                from pynep.calculate import NEP
            except ImportError as exc:
                raise RuntimeError("pynep backend requested but pynep is not installed") from exc
            self.calculator = NEP(model_file=str(path))
            self.backend_versions = {"backend": backend, "pynep": importlib.metadata.version("pynep"),
                                     "device": "cpu"}
        elif model["type"] == "custom":
            raise NotImplementedError("custom adapter is a reserved extension; implement and review it before use")
        else:
            raise ValueError("Unsupported model type/backend: %s/%s" % (model["type"], backend))

    def predict(self, atoms):
        atoms = atoms.copy()
        atoms.calc = self.calculator
        energy = float(atoms.get_potential_energy())
        forces = np.asarray(atoms.get_forces(apply_constraint=False), dtype=float)
        stress = np.asarray(atoms.get_stress(voigt=True), dtype=float)
        if forces.shape != (len(atoms), 3) or stress.shape != (6,):
            raise ValueError("backend returned invalid force or stress shape")
        if not (np.isfinite(energy) and np.isfinite(forces).all() and np.isfinite(stress).all()):
            raise ValueError("backend returned non-finite prediction")
        return {"energy": energy, "forces": forces, "stress": stress}

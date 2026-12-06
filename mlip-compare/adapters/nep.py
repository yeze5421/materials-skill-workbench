"""GPUMD NEP prediction-only subprocess with isolated scratch files."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import numpy as np
from ase.io import write


def nep_virial_to_ase_stress(virial_per_atom, atom_count, volume):
    """GPUMD xx yy zz xy yz zx per atom -> ASE xx yy zz yz xz xy."""
    virial = np.asarray(virial_per_atom, dtype=float)
    if virial.shape != (6,) or atom_count <= 0 or not np.isfinite(volume) or volume <= 0:
        raise ValueError("Invalid NEP virial, atom count, or volume")
    return -virial[[0, 1, 2, 4, 5, 3]] * atom_count / volume


class NEPExecutableAdapter:
    def __init__(self, model, workdir):
        self.model = dict(model)
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.model_path = Path(model["file"]).resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError("NEP model missing: %s" % self.model_path)
        executable = model.get("executable")
        if not executable:
            raise ValueError("nep_exe backend requires explicitly configured model.executable")
        self.executable = Path(executable).expanduser().resolve()
        if not self.executable.is_file() or not os.access(self.executable, os.X_OK):
            raise FileNotFoundError("NEP executable missing or not executable: %s" % self.executable)
        first = self.model_path.open(encoding="utf-8").readline().split()
        if len(first) < 3 or not first[0].startswith("nep"):
            raise ValueError("Unsupported NEP model header")
        try:
            n = int(first[1])
        except ValueError as exc:
            raise ValueError("Unsupported NEP model species header") from exc
        self.species = first[2:]
        if n <= 0 or len(self.species) != n:
            raise ValueError("NEP model species count does not match header")
        from hashlib import sha256
        h = sha256()
        with self.executable.open("rb") as f:
            for block in iter(lambda: f.read(1024*1024), b""):
                h.update(block)
        self.backend_versions = {"backend": "nep_exe", "executable": str(self.executable),
                                 "executable_sha256": h.hexdigest(),
                                 "nep_output_precision": "six significant digits (%g)"}

    def predict(self, atoms):
        if not set(atoms.get_chemical_symbols()) <= set(self.species):
            raise ValueError("structure contains species not present in NEP model")
        if not atoms.pbc.all() or atoms.get_volume() <= 0:
            raise ValueError("NEP executable adapter requires a fully periodic positive-volume structure")
        with tempfile.TemporaryDirectory(prefix="nep_prediction_", dir=self.workdir) as temporary:
            scratch = Path(temporary)
            shutil.copyfile(self.model_path, scratch / "nep.txt")
            # Explicit prediction mode is the only executable mode used here.
            (scratch / "nep.in").write_text("type %d %s\nprediction 1\n" %
                                             (len(self.species), " ".join(self.species)), encoding="utf-8")
            sample = atoms.copy()
            sample.calc = None
            sample.info.clear()
            sample.info["energy"] = 0.0
            sample.arrays["force"] = np.zeros((len(sample), 3))
            write(str(scratch / "train.xyz"), sample, format="extxyz")
            process = subprocess.run([str(self.executable)], cwd=scratch, capture_output=True,
                                     text=True, timeout=int(self.model.get("prediction_timeout_seconds", 600)))
            if process.returncode:
                raise RuntimeError("NEP prediction failed (%s): %s" %
                                   (process.returncode, (process.stderr or process.stdout)[-4000:]))
            energy = np.loadtxt(scratch / "energy_train.out", ndmin=2)
            forces = np.loadtxt(scratch / "force_train.out", ndmin=2)
            virial = np.loadtxt(scratch / "virial_train.out", ndmin=2)
            if energy.shape[0] != 1 or energy.shape[1] < 1 or forces.shape[0] != len(atoms) or forces.shape[1] < 3 or virial.shape[0] != 1 or virial.shape[1] < 6:
                raise ValueError("NEP prediction output has unexpected shape")
            result = {"energy": float(energy[0, 0] * len(atoms)),
                      "forces": np.asarray(forces[:, :3], dtype=float),
                      "stress": nep_virial_to_ase_stress(virial[0, :6], len(atoms), atoms.get_volume())}
            if not all(np.isfinite(x).all() for x in map(np.asarray, result.values())):
                raise ValueError("NEP prediction returned non-finite values")
            return result

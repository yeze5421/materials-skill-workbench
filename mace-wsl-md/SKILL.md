---
name: mace-wsl-md
description: Set up reusable ASE/MACE single-point, fixed-cell relaxation and molecular-dynamics jobs in WSL from structure files and JSON configuration. Use when changing material systems, MACE checkpoints or simulation parameters, benchmarking capacity, or continuing these jobs; not for training MACE models.
---

# MACE jobs in WSL

Use the bundled runner so changing a material does not require editing Python. Keep the skill package separate from simulation projects and their outputs.

## Choose the input and operation

- Read [configuration and commands](references/configuration.md) when creating or changing a job. The ready templates are `assets/mos2-ws2.json` and `assets/cu.json`.
- Use a prepared POSCAR/CIF/XYZ/extxyz/ASE trajectory for a new system. Preserve the user's cell and constraints. Plain XYZ may lack a cell; validate periodic vectors. POSCAR usually reads as 3D periodic, so explicitly configure `[true,true,false]` for an intended 2D slab. Do not turn repeating a cell into a claim that a commensurate twisted heterojunction was constructed.

## Create and run a reusable project

1. Run `scripts/init_project.py --out <new-directory> --sample cu` for bulk copper or `--sample mos2-ws2 --structure /path/to/slab.vasp` with the target WSL Python. The destination must not exist. It copies an editable `config.json`, structure, launcher and runner, and remembers that Python in `python.path`.
2. Replace `structure.file` and edit configuration. Relative paths are resolved against `config.json`, not the shell's working directory. Explicitly select the model and requested operation.
3. Run `bash <project>/run.sh --check`. This reads the structure and validates configuration without importing PyTorch or running CUDA; it is not a model-accuracy test.
4. Run an appropriately small actual calculation with the configured model. Where a large GPU task is already active, do independent setup and CPU validation; do not terminate or restart that task to validate this skill. The runner's lock must be shared with any existing launchers on that GPU.
5. Start the requested job with `bash <project>/run.sh`. It returns the PID and a unique output directory. A returned PID is not proof of success; inspect `run.log` and require `summary.json` with `status=complete`. A relaxation with `status=not_converged` is not successful convergence.

Every job freezes its input, resolved configuration and runner source, records hashes, and creates its own trajectory and atomic checkpoint. Never validate duplicate handling by launching an old script against live output filenames; hold a controlled test lock or use an isolated test project.

## Model and simulation invariants

- `family=mp`, `name=small|medium|large` explicitly selects the original MACE-MP-0 models. A different MP alias is a different model. `family=off` supports MACE-OFF23; `family=local` loads a trusted energy/force `.model` checkpoint. Validate head selection and elemental coverage. Do not silently fall back to a different head or model.
- Model loading uses full Python objects, so establish provenance of custom checkpoints. The compatibility environment flag is scoped to the worker process. Do not load untrusted model files.
- Precision, optional CuEq, D3, device and memory cap are configuration options. Optional dependencies are checked and missing ones produce an error; do not change packages used by another running simulation. D3 with OFF is rejected; for a custom potential, check whether dispersion is already included before enabling it.
- Cutoff, architecture and training hyperparameters are learned-model properties, not ordinary MD runtime knobs. Changing these requires an appropriate model/training workflow, not editing loaded weights.
- The helper supports single-point, fixed-cell FIRE relaxation, and fixed-cell Langevin NVT. It does not implement NPT, cell optimization, model training or arbitrary charge/spin-dependent model interfaces. Extend only when the requested task needs it.
- Raw MACE energies/forces, positions and velocities are saved on detached snapshots. Changing live `Atoms.info` just before trajectory writing can invalidate MACE's cache and silently omit properties; preserve the snapshot approach.
- Restart requires a checkpoint from this runner, matching potential fingerprint, cell boundary conditions and velocities. Preserve positions and momenta; disclose that thermostat RNG is reinitialized. `steps` means additional steps. To change the potential, start a new calculation using the checkpoint as a structure, with new velocities for MD.
- Capacity results apply to the measured model, geometry, precision and backend. Test after material/model/dispersion changes. Distinguish successful execution from structural equilibration and physical validation.

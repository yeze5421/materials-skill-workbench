#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert VASP static-SCF calculations to a checked NEP/MACE train.xyz.

Python standard library only. Run: python3 vasp_to_train.py
Use --root PATH for a single calculation or a batch of calculation folders.
Use --recursive only when calculations are nested deeper than one level.
Audit without publishing XYZ: python3 vasp_to_train.py --check-only
Default energy is TOTEN; --energy sigma0 selects energy(sigma->0).

POSCAR symbols, output pseudopotentials, counts and geometry must agree.
An element conflict is an error, never an instruction to rename atoms.
All folders must pass by default; --allow-partial explicitly permits a subset.
Existing output is backed up before successful replacement.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET


ELEMENTS = set((
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba "
    "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb "
    "Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh "
    "Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split())
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:(?:[EeDd][+-]?\d+)|(?:[+-]\d{2,3}(?![\d.])))?"
NUMBER_RE = re.compile(NUMBER)
KBAR_TO_EV_A3 = 1.0 / 1602.176634


def number(text):
    value = text.strip().replace("d", "E").replace("D", "E")
    if "e" not in value.lower():
        value = re.sub(r"(?<=\d)([+-]\d+)$", r"E\1", value)
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite numeric value: " + text)
    return result


def numbers_in(text):
    if re.search(r"\bnan\b|\binf(?:inity)?\b|\*{3,}", text, re.I):
        raise ValueError("non-finite or overflowed numerical output")
    return [number(x) for x in NUMBER_RE.findall(text)]


def determinant(matrix):
    a, b, c = matrix[0]
    d, e, f = matrix[1]
    g, h, i = matrix[2]
    return a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g)


def inverse(matrix):
    a, b, c = matrix[0]
    d, e, f = matrix[1]
    g, h, i = matrix[2]
    det = determinant(matrix)
    if not math.isfinite(det) or abs(det) < 1e-12:
        raise ValueError("singular or invalid cell")
    return [[x/det for x in row] for row in
            ((e*i-f*h, c*h-b*i, b*f-c*e),
             (f*g-d*i, a*i-c*g, c*d-a*f),
             (d*h-e*g, b*g-a*h, a*e-b*d))]


def multiply(vector, matrix):
    return [sum(vector[k]*matrix[k][j] for k in range(3)) for j in range(3)]


def read_poscar(path):
    lines = path.read_text(encoding="utf-8-sig", errors="strict").splitlines()
    if len(lines) < 8:
        raise ValueError("POSCAR is incomplete")
    scales = [number(x) for x in lines[1].split()]
    cell = [[number(x) for x in line.split()] for line in lines[2:5]]
    if any(len(row) != 3 for row in cell):
        raise ValueError("POSCAR cell needs three vectors")
    if len(scales) == 1:
        s = scales[0]
        if s < 0:
            volume = abs(determinant(cell))
            if volume <= 0:
                raise ValueError("invalid POSCAR cell")
            s = (-s/volume)**(1.0/3.0)
        scales = [s]*3
    if len(scales) != 3 or any(s <= 0 for s in scales):
        raise ValueError("invalid POSCAR scaling factors")
    cell = [[row[j]*scales[j] for j in range(3)] for row in cell]
    inverse(cell)
    species = lines[5].split()
    if not species or any(s not in ELEMENTS for s in species):
        raise ValueError("POSCAR needs explicit valid symbols on line 6 (VASP 5/6), e.g. Ga O")
    counts = [int(x) for x in lines[6].split()]
    if len(counts) != len(species) or any(n <= 0 for n in counts):
        raise ValueError("POSCAR species/count groups do not agree")
    symbols = [s for s, n in zip(species, counts) for _ in range(n)]
    cursor = 7
    if lines[cursor].lstrip().lower().startswith("s"):
        cursor += 1
    mode = lines[cursor].strip().lower()
    if not mode or mode[0] not in ("d", "c", "k"):
        raise ValueError("missing POSCAR Direct/Cartesian coordinate mode")
    cursor += 1
    if len(lines) < cursor + len(symbols):
        raise ValueError("POSCAR has fewer position rows than atoms")
    positions = []
    for line in lines[cursor:cursor + len(symbols)]:
        fields = line.split()
        if len(fields) < 3:
            raise ValueError("incomplete POSCAR coordinate row")
        vector = [number(x) for x in fields[:3]]
        positions.append(multiply(vector, cell) if mode[0] == "d"
                         else [vector[j]*scales[j] for j in range(3)])
    return dict(species=species, counts=counts, symbols=symbols, cell=cell, positions=positions)


def potential_symbol(title):
    for token in title.split():
        match = re.fullmatch(r"([A-Z][a-z]?)(?:_[A-Za-z0-9.+-]+|[0-9.]+)?", token)
        if match and match.group(1) in ELEMENTS:
            return match.group(1)
    raise ValueError("cannot identify element in pseudopotential title: " + title.strip())


def metadata_line(line, evidence):
    match = re.search(r"\bTITEL\s*=\s*(.+)", line)
    if match:
        evidence.setdefault("TITEL", []).append(potential_symbol(match.group(1)))
    match = re.search(r"\bVRHFIN\s*=\s*([A-Z][a-z]?)\s*:", line)
    if match:
        evidence.setdefault("VRHFIN", []).append(match.group(1))
    match = re.match(r"\s*POTCAR:\s*(.+)", line)
    if match:
        evidence.setdefault("POTCAR", []).append(potential_symbol(match.group(1)))


def verify_species(poscar, evidence, source):
    if not evidence:
        raise ValueError(source + " lacks species/pseudopotential metadata; cannot verify elements")
    expected = poscar["species"]
    ntypes = len(expected)
    for label, observed in evidence.items():
        if not observed or len(observed) % ntypes:
            raise ValueError("invalid %s/%s species list: %s" % (source, label, " ".join(observed)))
        if any(observed[i:i + ntypes] != expected for i in range(0, len(observed), ntypes)):
            raise ValueError("ELEMENT_MISMATCH: POSCAR=%s; %s/%s=%s. "
                             "Check the potentials used by VASP; energies/forces cannot be fixed by renaming atoms."
                             % (" ".join(expected), source, label, " ".join(observed)))


def check_local_potcar(folder, poscar):
    path = folder / "POTCAR"
    if path.is_file():
        evidence = {}
        with path.open(errors="replace") as handle:
            for line in handle:
                metadata_line(line, evidence)
        verify_species(poscar, evidence, "POTCAR file")


def read_outcar(path, poscar):
    evidence = {}
    count_groups = nions = cell = None
    positions = forces = stress = None
    free = sigma0 = ediff = icharg = changes = None
    converged = None
    finished = False
    force_blocks = 0
    with path.open(errors="replace") as handle:
        for line in handle:
            metadata_line(line, evidence)
            for key in ("ICHARG", "EDIFF", "NIONS"):
                match = re.search(r"\b" + key + r"\s*=\s*(\S+)", line)
                if match:
                    if key == "ICHARG":
                        icharg = int(match.group(1))
                    elif key == "EDIFF":
                        ediff = number(match.group(1))
                    else:
                        nions = int(match.group(1))
            if "ions per type" in line:
                count_groups = [int(x) for x in line.split("=", 1)[1].split()]
            if "direct lattice vectors" in line and "reciprocal" in line:
                rows = [numbers_in(next(handle, "")) for _ in range(3)]
                if any(len(row) < 3 for row in rows):
                    raise ValueError("incomplete OUTCAR cell block")
                cell = [row[:3] for row in rows]
            if "total energy-change" in line and "MIXING" not in line:
                changes = numbers_in(line.split(":", 1)[-1])
            if "aborting loop" in line:
                converged = "because EDIFF is reached" in line
            if re.match(r"\s*in\s+kB\b", line):
                values = numbers_in(re.sub(r"^\s*in\s+kB\s*", "", line))
                if len(values) != 6:
                    raise ValueError("invalid OUTCAR stress tensor")
                xx, yy, zz, xy, yz, zx = [-x*KBAR_TO_EV_A3 for x in values]
                stress = [[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]]
            if "POSITION" in line and "TOTAL-FORCE" in line:
                verify_species(poscar, evidence, "OUTCAR")
                if count_groups != poscar["counts"] or nions != len(poscar["symbols"]):
                    raise ValueError("ATOM_COUNT_MISMATCH: POSCAR counts=%s; OUTCAR counts=%s, NIONS=%s"
                                     % (poscar["counts"], count_groups, nions))
                force_blocks += 1
                next(handle, "")
                rows = [numbers_in(next(handle, "")) for _ in poscar["symbols"]]
                if any(len(row) != 6 for row in rows):
                    raise ValueError("incomplete/invalid OUTCAR position-force block")
                positions, forces = [r[:3] for r in rows], [r[3:] for r in rows]
            if force_blocks:
                match = re.search(r"free\s+energy\s+TOTEN\s*=\s*(" + NUMBER + r")", line)
                if match:
                    free = number(match.group(1))
                match = re.search(r"energy\s*\(\s*sigma\s*->\s*0\s*\)\s*=\s*(" + NUMBER + r")", line)
                if match:
                    sigma0 = number(match.group(1))
            if "General timing and accounting" in line:
                finished = True
    verify_species(poscar, evidence, "OUTCAR")
    if count_groups != poscar["counts"] or nions != len(poscar["symbols"]):
        raise ValueError("ATOM_COUNT_MISMATCH: POSCAR counts=%s; OUTCAR counts=%s, NIONS=%s"
                         % (poscar["counts"], count_groups, nions))
    if force_blocks != 1:
        raise ValueError("expected one static force block, found %d" % force_blocks)
    if not finished:
        raise ValueError("OUTCAR has no normal-completion footer")
    if icharg is None or not 0 <= icharg < 10:
        raise ValueError("missing ICHARG or ICHARG >= 10: not verified as self-consistent")
    if ediff is None or ediff <= 0:
        raise ValueError("missing/invalid EDIFF")
    if converged is None:
        converged = changes is not None and len(changes) == 2 and all(abs(x) < ediff for x in changes)
    if not converged:
        raise ValueError("electronic convergence not confirmed in OUTCAR")
    if cell is None or free is None or positions is None:
        raise ValueError("missing final cell, TOTEN, positions or forces")
    return dict(cell=cell, positions=positions, forces=forces, stress=stress,
                free=free, sigma0=sigma0, source="OUTCAR", evidence=evidence)


def xml_matrix(parent, query):
    node = parent.find(query)
    if node is None:
        return None
    rows = [[number(x) for x in child.text.split()] for child in node.findall("v")]
    if not rows or any(len(row) != 3 for row in rows):
        raise ValueError("invalid XML matrix: " + query)
    return rows


def xml_energy(parent, name):
    node = parent.find('energy/i[@name="%s"]' % name)
    if node is None or node.text is None:
        raise ValueError("XML is missing " + name)
    return number(node.text)


def read_xml(path, poscar):
    root = ET.parse(path).getroot()
    calculations = root.findall("calculation")
    if len(calculations) != 1:
        raise ValueError("expected one static XML calculation, found %d" % len(calculations))
    step = calculations[0]
    atom_rows = root.findall('./atominfo/array[@name="atoms"]/set/rc')
    symbols = [row.findall("c")[0].text.strip() for row in atom_rows]
    if symbols != poscar["symbols"]:
        raise ValueError("ELEMENT_MISMATCH: POSCAR=%s; XML atoms=%s"
                         % (" ".join(poscar["species"]), " ".join(dict.fromkeys(symbols))))
    atom_types = root.findall('./atominfo/array[@name="atomtypes"]/set/rc')
    evidence = {"atoms": list(poscar["species"])}
    columns = [[c.text.strip() for c in row.findall("c")] for row in atom_types]
    if not columns or any(len(c) < 5 for c in columns):
        raise ValueError("XML lacks atomtype pseudopotential metadata; cannot verify actual elements")
    if [int(c[0]) for c in columns] != poscar["counts"]:
        raise ValueError("XML/POSCAR atom counts disagree")
    evidence["atomtypes"] = [c[1] for c in columns]
    evidence["pseudopotentials"] = [potential_symbol(c[4]) for c in columns]
    verify_species(poscar, evidence, "vasprun.xml")
    pars = {node.get("name"): node.text for node in root.findall(".//parameters//i")}
    icharg = int(pars.get("ICHARG", "-1"))
    ediff = number(pars.get("EDIFF", "0"))
    nelm = int(pars.get("NELM", "0"))
    nscf = len(step.findall("scstep"))
    if not 0 <= icharg < 10 or ediff <= 0 or not 0 < nscf <= nelm:
        raise ValueError("XML does not describe a converged static SCF candidate")
    if number(pars.get("PSTRESS", "0")) != 0:
        raise ValueError("XML with PSTRESS != 0 requires OUTCAR to avoid energy ambiguity")
    oszicar = path.with_name("OSZICAR")
    if not oszicar.is_file():
        raise ValueError("XML-only conversion requires OSZICAR to verify SCF convergence")
    last = None
    for line in oszicar.read_text(errors="replace").splitlines():
        match = re.match(r"\s*[A-Za-z][A-Za-z0-9_-]*\s*:\s*(\d+)\s+(\S+)\s+(\S+)\s+(\S+)", line)
        if match:
            last = match.groups()
    if last is None or int(last[0]) != nscf or any(abs(number(x)) >= ediff for x in last[2:4]):
        raise ValueError("OSZICAR does not confirm dE and d eps < EDIFF")
    cell = xml_matrix(step, 'structure/crystal/varray[@name="basis"]')
    fractional = xml_matrix(step, 'structure/varray[@name="positions"]')
    forces = xml_matrix(step, 'varray[@name="forces"]')
    pressure = xml_matrix(step, 'varray[@name="stress"]')
    if cell is None or len(cell) != 3 or fractional is None or forces is None:
        raise ValueError("XML is missing final structure or forces")
    free = xml_energy(step, "e_fr_energy")
    last_scf = step.findall("scstep")[-1]
    try:
        # VASP's calculation/e_0_energy can mishandle energy corrections;
        # use the last electronic-step entropy correction, as ASE does.
        sigma0 = free + (xml_energy(last_scf, "e_0_energy") - xml_energy(last_scf, "e_fr_energy"))
    except ValueError:
        sigma0 = None
    return dict(cell=cell, positions=[multiply(p, cell) for p in fractional], forces=forces,
                stress=None if pressure is None else [[-x*KBAR_TO_EV_A3 for x in r] for r in pressure],
                free=free, sigma0=sigma0, source="vasprun.xml", evidence=evidence)


def validate_geometry(frame, poscar, tolerance):
    cell = frame["cell"]
    inv = inverse(cell)
    if max(abs(cell[i][j]-poscar["cell"][i][j]) for i in range(3) for j in range(3)) > tolerance:
        raise ValueError("POSCAR/output cell mismatch; expected a static calculation")
    if len(frame["positions"]) != len(poscar["symbols"]) or len(frame["forces"]) != len(poscar["symbols"]):
        raise ValueError("invalid output atom/force count")
    for actual, expected in zip(frame["positions"], poscar["positions"]):
        delta = multiply([x-y for x, y in zip(actual, expected)], inv)
        delta = multiply([x-round(x) for x in delta], cell)
        if math.sqrt(sum(x*x for x in delta)) > tolerance:
            raise ValueError("POSCAR/output positions or atom order differ; expected a static calculation")
    frame["volume"] = abs(determinant(cell))
    if frame["stress"] is not None:
        if len(frame["stress"]) != 3 or any(len(row) != 3 for row in frame["stress"]):
            raise ValueError("invalid stress shape")


def load_frame(folder, energy_kind, tolerance=1e-4):
    poscar = read_poscar(folder / "POSCAR")
    outcar, xml = folder / "OUTCAR", folder / "vasprun.xml"
    if outcar.is_file():
        frame = read_outcar(outcar, poscar)
    elif xml.is_file():
        frame = read_xml(xml, poscar)
    else:
        raise ValueError("missing OUTCAR and vasprun.xml")
    check_local_potcar(folder, poscar)
    validate_geometry(frame, poscar, tolerance)
    energy_key = "free" if energy_kind == "free" else "sigma0"
    if frame[energy_key] is None:
        raise ValueError("missing requested energy: " + energy_key)
    frame.update(symbols=poscar["symbols"], species=poscar["species"], counts=poscar["counts"],
                 energy=frame[energy_key], energy_kind=energy_kind)
    return frame


def format_numbers(values):
    return " ".join("%.16g" % x for x in values)


def flatten(matrix):
    return [x for row in matrix for x in row]


def source_id(relative_folder):
    # Keep the original numbered-folder IDs used by the benchmark scripts.
    if re.fullmatch(r"[0-9]+", relative_folder):
        return "dir_" + relative_folder
    label = re.sub(r"[^A-Za-z0-9_-]+", "_", relative_folder).strip("_")[:48] or "root"
    digest = hashlib.sha256(relative_folder.encode("utf-8")).hexdigest()[:12]
    return "dir_" + label + "_" + digest


def write_frame(handle, folder_name, frame):
    # ASE casts even quoted "000001" to an integer; ./ preserves the exact
    # relative path as text, including leading zeros and names like T/F.
    source_path = "." if folder_name == "." else "./" + folder_name
    header = ['Lattice="%s"' % format_numbers(flatten(frame["cell"])),
              "Properties=species:S:1:pos:R:3:force:R:3", "energy=%.16g" % frame["energy"],
              "REF_energy=%.16g" % frame["energy"], 'pbc="T T T"', "config_type=vasp_scf",
              "source_dir=" + source_id(folder_name),
              "source_path=" + json.dumps(source_path, ensure_ascii=False),
              "energy_kind=" + frame["energy_kind"],
              "symbol_source=POSCAR", "identity_check=verified", "source_file=" + frame["source"]]
    if frame["stress"] is not None:
        stress = flatten(frame["stress"])
        header += ['virial="%s"' % format_numbers([-x*frame["volume"] for x in stress]),
                   'REF_stress="%s"' % format_numbers(stress)]
    handle.write(str(len(frame["symbols"])) + "\n" + " ".join(header) + "\n")
    for symbol, position, force in zip(frame["symbols"], frame["positions"], frame["forces"]):
        handle.write("%s %s %s\n" % (symbol, format_numbers(position), format_numbers(force)))


def backup(path):
    if path.exists():
        destination = path.with_name(path.name + ".bak_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        shutil.copy2(path, destination)
        print("Backup: " + str(destination))


def atomic_write(path, write):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=path.parent, prefix=".vasp_convert_", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            write(handle)
        backup(path)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def natural_path_key(path, root):
    relative = path.relative_to(root).as_posix()
    parts = tuple((1, int(part)) if part.isdigit() else (0, part.casefold())
                  for part in re.split(r"([0-9]+)", relative))
    return parts, relative


def discover_folders(root, recursive=False):
    def has_output(folder):
        return any((folder / name).is_file() for name in ("OUTCAR", "vasprun.xml"))

    def candidate(folder):
        # Numbered but unfinished folders are included so missing SCF results
        # cannot silently disappear from a nominally complete data set.
        return ((folder / "POSCAR").is_file() or has_output(folder)
                or re.fullmatch(r"[0-9]+", folder.name) is not None)

    if not recursive:
        if has_output(root):
            return [root]
        folders = [p for p in root.iterdir() if p.is_dir() and not p.is_symlink() and candidate(p)]
        if not folders and (root / "POSCAR").is_file():
            folders = [root]
    else:
        folders = []
        def walk_error(error):
            raise error
        for current, directories, _ in os.walk(root, followlinks=False, onerror=walk_error):
            current = Path(current)
            directories[:] = [name for name in directories if not (current / name).is_symlink()]
            has_data = (current / "POSCAR").is_file() or has_output(current)
            empty_numbered = current != root and not directories and re.fullmatch(r"[0-9]+", current.name)
            if has_data or empty_numbered:
                folders.append(current)
    return sorted(folders, key=lambda path: natural_path_key(path, root))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("-o", "--output", type=Path, default=Path("train.xyz"))
    parser.add_argument("--energy", choices=("free", "sigma0"), default="free")
    parser.add_argument("--recursive", action="store_true", help="search nested calculation folders; do not follow directory symlinks")
    parser.add_argument("--check-only", action="store_true", help="validate folders and write CSV without publishing XYZ")
    parser.add_argument("--allow-partial", action="store_true", help="explicitly permit publishing only passing frames")
    parser.add_argument("--position-tolerance", type=float, default=1e-4, help="static geometry tolerance in Angstrom")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir() or not math.isfinite(args.position_tolerance) or args.position_tolerance <= 0:
        parser.error("invalid --root or --position-tolerance")
    folders = discover_folders(root, args.recursive)
    if not folders:
        parser.error("no calculation folders found; use a POSCAR/OUTCAR directory, a batch parent, or --recursive for nested folders")
    output = (args.output if args.output.is_absolute() else root / args.output).resolve()
    if output.suffix.lower() not in (".xyz", ".extxyz"):
        parser.error("output must end in .xyz or .extxyz")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = output.with_suffix(".conversion.csv")
    rows, accepted = [], []
    for folder in folders:
        relative = folder.relative_to(root).as_posix()
        try:
            frame = load_frame(folder, args.energy, args.position_tolerance)
        except (ValueError, OSError, ET.ParseError, StopIteration, IndexError) as exc:
            reason = " ".join(str(exc).split()) or type(exc).__name__
            rows.append([relative, "ERROR", "", "", "", "", "", args.energy, reason])
            print("[ERROR] %s: %s" % (relative, reason))
            continue
        accepted.append((relative, frame))
        rows.append([relative, "OK", frame["source"], len(frame["symbols"]),
                     " ".join(frame["species"]), " ".join(map(str, frame["counts"])),
                     "%.16g" % frame["energy"], args.energy, ""])
        print("[OK] %s: %s | counts %s | %d atoms | E=%.10f eV" %
              (relative, " ".join(frame["species"]), " ".join(map(str, frame["counts"])),
               len(frame["symbols"]), frame["energy"]))
    def write_report(handle):
        writer = csv.writer(handle)
        writer.writerow(["directory", "status", "source", "natoms", "verified_species", "counts", "energy_eV", "energy_kind", "reason"])
        writer.writerows(rows)
    atomic_write(report, write_report)
    failures = len(folders) - len(accepted)
    print("\nDirectories: %d | Valid: %d | Failed: %d" % (len(folders), len(accepted), failures))
    print("Report: " + str(report))
    if not accepted or (failures and not args.allow_partial):
        print("NO XYZ PUBLISHED. Existing train.xyz was not changed. Resolve the errors above.")
        return 2
    if args.check_only:
        print("CHECK ONLY: no XYZ written.")
        return 2 if failures else 0
    def write_xyz(handle):
        for name, frame in accepted:
            write_frame(handle, name, frame)
    atomic_write(output, write_xyz)
    print("Training data: " + str(output))
    print("Train: %d | No test/validation split." % len(accepted))
    return 2 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        sys.exit(2)

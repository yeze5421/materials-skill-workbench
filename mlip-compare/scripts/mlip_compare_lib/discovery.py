"""Read-only, bounded directory inventory that never resolves aliases for users."""
from __future__ import annotations

import os
from pathlib import Path


def discover(root, *, max_depth=5, max_entries=100000):
    """Return a draft, unconfirmed mapping suggestions and an inventory.

    Directory names and filenames are observational evidence, not confirmed
    method identities, test roles, model types, seeds or unit conventions.
    Symbolic-link directories are recorded but never traversed; this avoids
    silently leaving the requested root. Unreadable entries are reported.
    """
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("Discovery root must be an existing directory: %s" % root)
    if not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 0:
        raise ValueError("max_depth must be a nonnegative integer")
    if not isinstance(max_entries, int) or isinstance(max_entries, bool) or max_entries < 1:
        raise ValueError("max_entries must be a positive integer")
    inventory = {"root": str(root), "directories": [], "structure_files": [], "files": [],
                 "model_files": [], "vasp_candidates": [], "skipped_symlinks": [],
                 "errors": [], "truncated": False}
    entries_seen = 0
    stack = [(root, 0)]
    suggestions = []
    while stack:
        folder, depth = stack.pop()
        try:
            with os.scandir(folder) as stream:
                entries = sorted(stream, key=lambda x: x.name)
        except OSError as exc:
            inventory["errors"].append({"path": str(folder), "reason": str(exc)})
            continue
        names = {entry.name for entry in entries}
        if "POSCAR" in names and ("OUTCAR" in names or "vasprun.xml" in names):
            inventory["vasp_candidates"].append(str(folder))
        for entry in entries:
            entries_seen += 1
            if entries_seen > max_entries:
                inventory["truncated"] = True
                stack.clear()
                break
            path = Path(entry.path)
            try:
                if entry.is_symlink():
                    inventory["skipped_symlinks"].append(str(path))
                elif entry.is_dir(follow_symlinks=False):
                    inventory["directories"].append(str(path))
                    if depth == 0:
                        suggestions.append({"directory_name": entry.name, "path": str(path),
                                            "proposed_method_id": entry.name,
                                            "confirmed": False,
                                            "reason": "Literal directory name only; method role, alias and identity are unconfirmed."})
                    if depth < max_depth:
                        stack.append((path, depth + 1))
                elif entry.is_file(follow_symlinks=False):
                    inventory["files"].append(str(path))
                    if path.suffix.lower() in (".xyz", ".extxyz"):
                        inventory["structure_files"].append(str(path))
                    if path.name == "nep.txt" or path.suffix.lower() in (".model", ".pt"):
                        inventory["model_files"].append(str(path))
            except OSError as exc:
                inventory["errors"].append({"path": str(path), "reason": str(exc)})
    draft = {"output_root": None, "vasp_to_train": None,
             "test_sets": [], "methods": [], "models": [],
             "conventions": {"energy_key": None, "forces_key": None,
                             "stress_key": None, "stress_unit": None,
                             "stress_sign": None, "energy_reference": None},
             "analysis": {"bootstrap": {"n_resamples": 1000, "seed": 12345,
                                        "unit": "structure"}, "thresholds": {}}}
    return {"draft_config": draft, "mapping_suggestions": suggestions,
            "inventory": inventory,
            "open_questions": ["Select data/model paths and explicitly confirm aliases, in-distribution mappings, units and conventions.",
                               "Discovered model-like files may be compiled or intermediate outputs; identity and completed status are not established."]}

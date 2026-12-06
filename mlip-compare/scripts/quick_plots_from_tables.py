#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quick figures from an existing mlip-compare result run (tables only).

Reads 04_data_tables/{metrics,prediction_values,virial_prediction_values}.csv
and writes parity matrices for one training source plus grouped RMSE bar
charts for MACE vs NEP. Never modifies inputs, models or historical results.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROPS = (("energy", "eV/atom"), ("forces", "eV/Å"),
         ("stress", "eV/Å³"), ("virial", "eV"))
SOURCE_COLORS = {"ase": "#0072B2", "mc": "#D55E00", "mivs": "#009E73"}
TYPE_LABEL = {"nep": "NEP", "mace": "MACE", "mace_mp0_ft": "MACE-MP0"}


def _rows(path, keep=None):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if keep is None or keep(row):
                yield row


def _float(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def parity(config, source, out_dir):
    keep = lambda r: r["method"] == source and r["test_subset"] == "merged100"
    values = defaultdict(list)
    for name in ("prediction_values.csv", "virial_prediction_values.csv"):
        for row in _rows(config["tables"] / name, keep):
            key = (row["property"], row["model_type"], int(row["N"]))
            ref, pred = _float(row["reference"]), _float(row["prediction"])
            if ref is not None and pred is not None:
                values[key].append((ref, pred))
    metrics = {(r["property"], r["model_type"], int(r["N"])):
               (r["RMSE"], r["R2"]) for r in _rows(config["tables"] / "metrics.csv", keep)
               if r["test_subset"] == "merged100"}
    if not values:
        raise SystemExit("No prediction values for source %s on merged100" % source)
    sizes = sorted({key[2] for key in values})
    types = [t for t in ("nep", "mace", "mace_mp0_ft")
             if any(key[1] == t for key in values)]
    written = []
    for prop, unit in PROPS:
        if not any(key[0] == prop for key in values):
            continue
        fig, axes = plt.subplots(len(types), len(sizes), squeeze=False,
                                 figsize=(3.6 * len(sizes), 3.6 * len(types)))
        low = min(min(min(r, p) for r, p in values[k]) for k in values if k[0] == prop)
        high = max(max(max(r, p) for r, p in values[k]) for k in values if k[0] == prop)
        pad = (high - low) * 0.04 or 1.0
        for i, typ in enumerate(types):
            for j, n in enumerate(sizes):
                ax = axes[i][j]
                points = values.get((prop, typ, n), [])
                if points:
                    arr = np.asarray(points)
                    ax.scatter(arr[:, 0], arr[:, 1], s=9, alpha=.55,
                               color=SOURCE_COLORS.get(source, "#333333"), linewidths=0)
                ax.plot([low - pad, high + pad], [low - pad, high + pad],
                        color="#888888", lw=.9, ls="--")
                ax.set_xlim(low - pad, high + pad)
                ax.set_ylim(low - pad, high + pad)
                ax.set_aspect("equal", adjustable="box")
                ax.grid(alpha=.22)
                ax.tick_params(labelsize=9)
                if i == len(types) - 1:
                    ax.set_xlabel("Reference (%s)" % unit, fontsize=11)
                if j == 0:
                    ax.set_ylabel("%s predicted" % TYPE_LABEL.get(typ, typ), fontsize=11)
                rmse, r2 = metrics.get((prop, typ, n), ("", ""))
                text = "N=%d" % n
                if points:
                    text += "\nRMSE %s\nR² %s\nn=%d" % (
                        ("%.4g" % float(rmse)) if rmse != "" else "NA",
                        ("%.3f" % float(r2)) if r2 != "" else "NA", len(points))
                else:
                    text += "\nno data"
                ax.text(.04, .96, text, transform=ax.transAxes, va="top", fontsize=9,
                        bbox=dict(boxstyle="round", fc="white", ec="#cccccc", alpha=.85))
        n_structs = max((int(r["n_structs"]) for r in _rows(
            config["tables"] / "metrics.csv", keep) if r["property"] == prop), default=0)
        fig.suptitle("%s — %s: prediction vs reference (merged100, %d structures)"
                     % (source.upper(), prop, n_structs), fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, .96))
        for suffix, dpi in ((".png", 300), (".pdf", 300)):
            path = out_dir / ("quick_parity_%s_%s%s" % (source, prop, suffix))
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            written.append(path)
        plt.close(fig)
    return written


def bars(config, out_dir):
    rows = [r for r in _rows(config["tables"] / "metrics.csv")
            if r["test_subset"] == "merged100" and r["model_type"] in ("nep", "mace")]
    if not rows:
        raise SystemExit("No merged100 NEP/MACE metrics")
    sources = sorted({r["method"] for r in rows})
    sizes = sorted({int(r["N"]) for r in rows})
    lookup = {(r["method"], r["model_type"], int(r["N"]), r["property"]): _float(r["RMSE"])
              for r in rows}
    written = []
    width = 0.8 / max(1, len(sources))
    for prop, unit in PROPS:
        if not any(key[3] == prop for key in lookup):
            continue
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
        for ax, typ in zip(axes, ("mace", "nep")):
            for k, source in enumerate(sources):
                heights = [lookup.get((source, typ, n, prop)) for n in sizes]
                xs = np.arange(len(sizes)) + (k - (len(sources) - 1) / 2) * width
                ax.bar(xs, [h if h is not None else 0 for h in heights], width,
                       label=source, color=SOURCE_COLORS.get(source, "#666666"),
                       edgecolor="white", linewidth=.5)
                for x, h in zip(xs, heights):
                    if h is not None:
                        ax.text(x, h, "%.3g" % h, ha="center", va="bottom",
                                fontsize=7, rotation=90)
            ax.set_xticks(range(len(sizes)))
            ax.set_xticklabels(["N=%d" % n for n in sizes])
            ax.set_ylabel("RMSE (%s)" % unit, fontsize=12)
            ax.set_title("%s — %s" % (TYPE_LABEL[typ], prop), fontsize=12)
            ax.grid(axis="y", alpha=.25)
            ax.legend(fontsize=10)
        fig.suptitle("RMSE on merged100: MACE vs NEP across training sources", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, .95))
        for suffix in (".png", ".pdf"):
            path = out_dir / ("quick_bar_rmse_%s%s" % (prop, suffix))
            fig.savefig(path, dpi=300, bbox_inches="tight")
            written.append(path)
        plt.close(fig)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Existing result run directory")
    parser.add_argument("--source", default="mivs", help="Training source for parity plots")
    parser.add_argument("--out", type=Path, required=True, help="Figure output directory")
    args = parser.parse_args()
    config = {"tables": args.run.resolve() / "04_data_tables"}
    if not config["tables"].is_dir():
        raise SystemExit("Missing 04_data_tables under %s" % args.run)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    produced = parity(config, args.source, out_dir) + bars(config, out_dir)
    for path in produced:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

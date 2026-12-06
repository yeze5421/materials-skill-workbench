import csv
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plot_efs"))
from load_predictions import PropertyData
from metrics_tables import DETAIL, MARKDOWN, SUMMARY, export_tables, metric_rows


def prop(ref, predictions, frames=2):
    ref = np.array(ref, dtype=float)
    return PropertyData(ref, tuple(np.array(p, dtype=float) for p in predictions),
                        np.full(ref.size, "source"), frames)


def test_known_metrics_units_and_pooled_component_weighting():
    data = {
        "energy": prop([0, .002], [[.001, .001]]),
        "forces": prop([0, 1, 2, 3], [[0, 1, 2, 5]]),
        "stress": prop([0, 2], [[1, 3]]),
    }
    rows = metric_rows(data, ["model"])
    assert [r["unit"] for r in rows] == ["meV/atom", "eV/Å", "GPa"]
    assert [r["RMSE"] for r in rows] == pytest.approx([1, 1, 1])
    assert [r["MAE"] for r in rows] == pytest.approx([1, .5, 1])
    assert [r["R2"] for r in rows] == pytest.approx([0, .2, 0])
    assert [r["n_values"] for r in rows] == [2, 4, 2]
    assert [r["n_structures"] for r in rows] == [2, 2, 2]
    assert rows[0]["mean_error"] == pytest.approx(0)
    assert rows[0]["reference_std"] == pytest.approx(1)
    assert rows[1]["max_abs_error"] == 2


def test_r2_keeps_negative_values_and_does_not_correct_energy_offset():
    row = metric_rows({"energy": prop([0, 1], [[2, 3]])}, ["model"])[0]
    assert row["RMSE"] == 2000
    assert row["R2"] == -15


@pytest.mark.parametrize("ref,status", [([1, 1], "constant_reference"),
                                       ([1], "fewer_than_two_values")])
def test_undefined_r2_is_blank_in_csv_with_reason(tmp_path, ref, status):
    export_tables({"energy": prop(ref, [ref])}, ["perfect"], tmp_path)
    with (tmp_path / DETAIL).open(encoding="utf-8-sig") as stream:
        row = next(csv.DictReader(stream))
    assert row["R2"] == ""
    assert row["R2_status"] == status
    assert row["RMSE"] == "0.0"
    assert "—" in (tmp_path / MARKDOWN).read_text()


def test_tables_preserve_order_selected_properties_and_special_names(tmp_path):
    labels = ["ASE\n探索性 | <tag>", "MC-rattle"]
    data = {"stress": prop([0, 2], [[1, 3], [0, 2]]),
            "energy": prop([0, .001], [[0, .002], [0, .001]])}
    export_tables(data, labels, tmp_path)
    with (tmp_path / SUMMARY).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        assert reader.fieldnames[1] == "stress_RMSE (GPa)"
        assert all("forces" not in key for key in reader.fieldnames)
    assert [r["model"] for r in rows] == labels
    assert float(rows[1]["energy_RMSE (meV/atom)"]) == 0
    md = (tmp_path / MARKDOWN).read_text()
    assert "ASE<br>探索性 &#124; &lt;tag&gt;" in md
    assert (tmp_path / SUMMARY).read_bytes().startswith(b'\xef\xbb\xbf')


@pytest.mark.parametrize("prediction", [[0], [0, float("nan")], [0, float("inf")]])
def test_invalid_predictions_are_not_summarized(prediction):
    with pytest.raises(ValueError, match="有限数值"):
        metric_rows({"forces": prop([0, 1], [prediction])}, ["model"])


def test_table_bars_without_predictions_do_not_invent_metrics(tmp_path):
    assert export_tables(None, ["some value"], tmp_path) == []
    assert not list(tmp_path.iterdir())


def test_render_failure_does_not_replace_existing_metrics(tmp_path, monkeypatch):
    import plot_omat_comparison as plotting
    from appearance import Appearance
    target = tmp_path / SUMMARY
    target.write_text("previous table")
    def broken(*args, **kwargs):
        raise ValueError("drawing failed")
    monkeypatch.setattr(plotting, "summary", broken)
    with pytest.raises(ValueError, match="drawing failed"):
        plotting.export({"energy": prop([0, 1], [[0, 1]])}, ["model"],
                        {"figures": ["summary"], "text": "minimal", "language": "en"},
                        tmp_path, [], Appearance.for_models(1))
    assert target.read_text() == "previous table"
    assert not (tmp_path / DETAIL).exists()

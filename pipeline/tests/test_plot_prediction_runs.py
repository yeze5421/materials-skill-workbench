import hashlib
import json
from pathlib import Path
import runpy
import sys
import tomllib

import numpy as np
import pytest

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "plot_efs"))
from plot_omat_comparison import config_models
from prediction_runs import prediction_choices, resolve_prediction


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_run(root, *, statuses=("a",), failed=(), cache_model=None, excluded=0):
    (root / "predictions").mkdir(parents=True)
    (root / "04_data_tables").mkdir()
    outputs = []
    for model in statuses:
        cache = root / "predictions" / (model + ".npz")
        meta = dict(model_id=cache_model or model, test_id="fresh", total=2, status="complete",
                    failed=[], method="method" if model == "a" else "other", N=10)
        np.savez(cache, metadata_json=json.dumps(meta), ids=["one", "two"])
        outputs.append(dict(model_id=model, test_id="fresh", successful=2, failed=[],
                            file="/moved/predictions/" + cache.name, sha256=digest(cache)))
    prediction = dict(status="partial" if failed else "complete", validation_key="abc", outputs=outputs,
                      skipped_models=[dict(model_id=m) for m in failed])
    check = dict(validation_key="abc", models=[dict(model_id=m, status="passed") for m in statuses])
    validation = dict(blocking_errors=[], test_sets=[dict(id="fresh", total=2+excluded, accepted=2, excluded=excluded)],
                      leakage=dict(exact=[dict(test_set="fresh", method="method", N=10, test="two")]))
    for relative, doc in (("prediction_report.json", prediction), ("selfcheck.json", check),
                          ("04_data_tables/validation.json", validation)):
        (root / relative).write_text(json.dumps(doc))
    hashes = {p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*") if p.is_file()}
    (root / "manifest.json").write_text(json.dumps(dict(stage_status="partial" if failed else "success", artifacts=hashes)))
    return root


def test_resolved_moved_run_and_file_order(tmp_path):
    root = make_run(tmp_path / "moved")
    evidence = []
    entries = config_models([dict(name="file model", file="file.npz"), dict(name="run model", run="moved")],
                            tmp_path, evidence)
    assert entries == [("file model", "file.npz"), ("run model", str(root / "predictions/a.npz"))]
    assert evidence[0]["known_exact_overlap"] == 1
    assert evidence[0]["name"] == "run model" and evidence[0]["successful"] == 2


def test_multimodel_and_partial_selection(tmp_path):
    root = make_run(tmp_path / "multi", statuses=("b", "a"), failed=("skipped",))
    with pytest.raises(ValueError, match="model_id"):
        resolve_prediction(root)
    with pytest.raises(ValueError, match="0 个预测"):
        resolve_prediction(root, model_id="skipped")
    cache, info = resolve_prediction(root, model_id="a", test_id="fresh")
    assert cache.name == "a.npz" and info["prediction_status"] == "partial"
    evidence = []
    config_models([dict(name=m, run=str(root), model_id=m) for m in ("b", "a")], tmp_path, evidence)
    assert [item["known_exact_overlap"] for item in evidence] == [0, 1]


@pytest.mark.parametrize("relative", ["predictions/a.npz", "prediction_report.json", "04_data_tables/validation.json",
                                      "selfcheck.json"])
def test_checks_each_selected_artifact_hash(tmp_path, relative):
    root = make_run(tmp_path / "run")
    with (root / relative).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        resolve_prediction(root)


def test_rejects_partial_coverage_and_mislabelled_cache(tmp_path):
    root = make_run(tmp_path / "excluded", excluded=1)
    with pytest.raises(ValueError, match="覆盖率"):
        resolve_prediction(root)
    root = make_run(tmp_path / "mislabelled", cache_model="other")
    with pytest.raises(ValueError, match="内部标识"):
        config_models([dict(name="my model", run=str(root))], tmp_path)


def test_task_relative_yaml_run_with_optional_parameters(tmp_path):
    api = runpy.run_path(str(PACKAGE / "run_figures.py"))
    (tmp_path / "params").mkdir()
    (tmp_path / "params/plot.toml").write_text('[plot]\nfigures=["detail"]\n')
    task = tmp_path / "INPUT"
    for header, expected in [("", ["overview", "bars"]), ("parameters: params/plot.toml\n", ["detail"])]:
        task.write_text("skill: pipeline\n" + header + "inputs:\n  models:\n"
                        "    - {name: first, run: compare/results, model_id: m}\noutput: figures\n")
        with api["effective_config"](task) as config:
            plot = tomllib.loads(config.read_text())["plot"]
            assert plot["figures"] == expected
            assert plot["models"] == [dict(name="first", run=str(tmp_path/"compare/results"), model_id="m")]
            assert plot["out"] == str(tmp_path/"figures")


def test_report_choices_in_order_skip_partial_outputs(tmp_path):
    root = make_run(tmp_path / "partial", statuses=("b", "a", "skipped", "incomplete"), failed=("skipped",))
    path = root / "prediction_report.json"
    report = json.loads(path.read_text())
    report["outputs"][-1]["failed"] = ["one"]
    path.write_text(json.dumps(report))
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifacts"][path.name] = digest(path)
    manifest_path.write_text(json.dumps(manifest))
    assert prediction_choices(root) == [dict(model_id="b", test_id="fresh"), dict(model_id="a", test_id="fresh")]
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="SHA-256"):
        prediction_choices(root)


def test_report_has_no_successful_combinations(tmp_path):
    root = make_run(tmp_path / "failed", statuses=(), failed=("model",))
    with pytest.raises(ValueError, match="没有成功"):
        prediction_choices(root)

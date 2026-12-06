"""Batch job boundaries and mocked dispatch; no actual model prediction."""
import copy
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import sys
import unittest
from unittest.mock import patch


TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))
import test_compare_job_entry as single_job_fixture

PROJECT = TESTS.parent


class CompareBatchTests(unittest.TestCase):
    def setUp(self):
        self.fixture = single_job_fixture.CompareJobEntryTests()
        self.fixture.setUp()
        self.root = self.fixture.root
        self.data = self.fixture.data
        base = self.fixture.config
        self.config = {
            "output_root": "batch comparisons",
            "conventions": copy.deepcopy(base["conventions"]),
            "analysis": copy.deepcopy(base["analysis"]),
            "continue_on_error": True,
            "groups": [{"id": group_id,
                        "test_sets": copy.deepcopy(base["test_sets"]),
                        "methods": copy.deepcopy(base["methods"]),
                        "models": copy.deepcopy(base["models"])}
                       for group_id in ("group_a", "group_b")],
        }

    def tearDown(self):
        self.fixture.tearDown()

    def write_config(self, config=None):
        path = self.root / "compare.yaml"
        path.write_text(json.dumps(self.config if config is None else config, indent=2), encoding="utf-8")
        return path

    def execute(self, *arguments, **kwargs):
        return self.fixture.execute(*arguments, **kwargs)

    def modules(self):
        entry = self.fixture.load_entry()
        import compare_batch
        return entry, compare_batch

    def summary(self, directory_name="batch comparisons"):
        summaries = list((self.root / directory_name).glob("*/batch_summary.json"))
        self.assertEqual(len(summaries), 1)
        path = summaries[0]
        data = json.loads(path.read_text(encoding="utf-8"))
        with path.with_suffix(".csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["group_id"] for row in rows], [row["group_id"] for row in data["groups"]])
        self.assertEqual([row["status"] for row in rows], [row["status"] for row in data["groups"]])
        self.assertTrue((path.parent / "README_batch.md").is_file())
        return path.parent, data, rows

    def fake_runner(self, calls, outcomes=None, mutate_source=None):
        outcomes = outcomes or {}

        def run(config_path, log_path, plots=False):
            import yaml
            self.assertTrue(config_path.is_file())
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            identifier = config["batch_origin"]["group_id"]
            # Every native input must still reference the original read-only
            # job inputs after the effective config has moved into results.
            self.assertEqual(config["test_sets"][0]["path"], str(self.data / "test.xyz"))
            self.assertEqual(config["models"][0]["file"], str(self.data / "model.txt"))
            train = config["methods"][0]["train_sets"][0]
            for key, filename in (("path", "train.xyz"), ("fit_path", "fit.xyz"),
                                  ("valid_path", "valid.xyz"), ("split_record", "split.csv")):
                self.assertEqual(train[key], str(self.data / filename))
            calls.append({"id": identifier, "config_path": config_path, "config": config, "plots": plots})
            state = outcomes.get(identifier, "success")
            code = {"success": 0, "partial": 1, "failed": 2}[state]
            native_run = Path(config["output_root"]) / "FAKE_NATIVE_RUN"
            native_run.mkdir(parents=True)
            manifest = {"validation_status": "failed" if state == "failed" else "passed",
                        "stage_status": "partial" if state == "partial" else "success" if state == "success" else "failed"}
            (native_run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            if state != "failed":
                (native_run / "prediction_report.json").write_text(json.dumps({
                    "status": "complete" if state == "success" else "partial", "outputs": [{"successful": 1}],
                }), encoding="utf-8")
                (native_run / "README_report.md").write_text("# FAKE test-only report\n", encoding="utf-8")
            log_path.write_text("FAKE native dispatch; no model evaluated\n", encoding="utf-8")
            if mutate_source is not None and len(calls) == 1:
                mutate_source.write_text("# changed after frozen batch dispatch began\ngroups: []\n", encoding="utf-8")
            return code, None

        return run

    def test_batch_previews_do_not_create_results_or_change_any_input(self):
        self.write_config()
        before = {path.name: path.read_bytes() for path in self.data.iterdir()}
        for arguments in ((), ("--check",), ("--dry-run",)):
            with self.subTest(arguments=arguments):
                message = self.execute(*arguments)
                self.assertIn("group_a", message)
                self.assertIn("group_b", message)
                self.assertFalse((self.root / "batch comparisons").exists())
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.data.iterdir()})

    def test_group_local_model_source_and_test_ids_may_repeat_between_groups(self):
        # Both groups deliberately contain the same model/source/test IDs.
        self.write_config()
        self.execute("--check")
        self.assertFalse((self.root / "batch comparisons").exists())

    def test_group_override_preserves_multiple_models_and_sources(self):
        entry, batch = self.modules()
        config = copy.deepcopy(self.config)
        group = config["groups"][0]
        second_method = copy.deepcopy(group["methods"][0])
        second_method["id"] = "source_b"
        group["methods"].append(second_method)
        second_model = copy.deepcopy(group["models"][0])
        second_model.update(id="other", method="source_b")
        group["models"].append(second_model)
        group["overrides"] = {"models": [{"seed": 42}], "analysis": {"threads": 2}}
        planned = batch.plan_batch(self.root / "compare.yaml", config, entry.validate_mapping)
        first = planned["groups"][0]["config"]
        self.assertEqual([row["id"] for row in first["models"]], ["nep_n5", "other"])
        self.assertEqual([row["id"] for row in first["methods"]], ["source_a", "source_b"])
        self.assertEqual(first["models"][0]["seed"], 42)
        self.assertEqual(first["models"][1]["seed"], 7)
        self.assertEqual(first["analysis"]["threads"], 2)

    def test_empty_invalid_and_duplicate_group_ids_are_rejected(self):
        duplicate = [copy.deepcopy(self.config["groups"][0]), copy.deepcopy(self.config["groups"][0])]
        for groups in ([], "group_a", duplicate):
            with self.subTest(groups=groups):
                config = copy.deepcopy(self.config)
                config["groups"] = groups
                self.write_config(config)
                self.execute("--check", success=False)
                self.assertFalse((self.root / "batch comparisons").exists())

    def test_case_conflicting_group_ids_are_rejected(self):
        config = copy.deepcopy(self.config)
        config["groups"][0]["id"] = "Group_A"
        config["groups"][1]["id"] = "group_a"
        self.write_config(config)
        message = self.execute("--check", success=False)
        self.assertIn("case", message.lower())
        self.assertFalse((self.root / "batch comparisons").exists())

    def test_each_group_must_use_exactly_one_unified_test(self):
        for tests in ([], [self.config["groups"][0]["test_sets"][0],
                           {**self.config["groups"][0]["test_sets"][0], "id": "second"}]):
            config = copy.deepcopy(self.config)
            config["groups"][0]["test_sets"] = tests
            self.write_config(config)
            self.execute("--check", success=False)
            self.assertFalse((self.root / "batch comparisons").exists())

    def test_group_cannot_override_isolated_batch_output(self):
        config = copy.deepcopy(self.config)
        config["groups"][0]["output_root"] = "unsafe group output"
        self.write_config(config)
        message = self.execute("--check", success=False)
        self.assertIn("output_root", message)
        self.assertFalse((self.root / "unsafe group output").exists())
        self.assertFalse((self.root / "batch comparisons").exists())

    def test_continue_on_error_requires_boolean(self):
        for value in ("false", 0, 1, None):
            with self.subTest(value=value):
                config = copy.deepcopy(self.config)
                config["continue_on_error"] = value
                self.write_config(config)
                message = self.execute("--check", success=False)
                self.assertIn("continue_on_error", message)
                self.assertFalse((self.root / "batch comparisons").exists())

    def test_batch_output_must_be_explicit(self):
        config = copy.deepcopy(self.config)
        config.pop("output_root")
        self.write_config(config)
        message = self.execute("--check", success=False)
        self.assertIn("output_root", message)

    def test_global_input_protection_catches_another_groups_output(self):
        config = copy.deepcopy(self.config)
        protected = self.root / "batch comparisons" / "_preview" / "groups" / "group_a"
        protected.mkdir(parents=True)
        marker = protected / "original_input.dat"
        marker.write_text("must remain unchanged", encoding="utf-8")
        converter = self.root / "not-executed-converter.py"
        converter.write_text("# Input metadata only; never execute in preview\n", encoding="utf-8")
        config["groups"][1]["test_sets"][0]["path"] = str(protected)
        config["groups"][1]["vasp_to_train"] = converter.name
        config["groups"][1]["conventions"] = {"vasp_energy_kind": "free"}
        self.write_config(config)
        before = {str(path.relative_to(self.root)): path.read_bytes()
                  for path in self.root.rglob("*") if path.is_file()}
        message = self.execute("--check", success=False)
        self.assertIn("input", message.lower())
        self.assertEqual(before, {str(path.relative_to(self.root)): path.read_bytes()
                                  for path in self.root.rglob("*") if path.is_file()})

    def test_common_defaults_merge_with_group_overrides_without_cross_group_leakage(self):
        config = copy.deepcopy(self.config)
        config["groups"][1]["analysis"] = {"threads": 2, "bootstrap": {"seed": 99}}
        path = self.write_config(config)
        entry, batch = self.modules()
        plan = batch.plan_batch(path, config, entry.validate_mapping)
        first, second = [group["config"] for group in plan["groups"]]
        self.assertEqual(first["analysis"]["threads"], 1)
        self.assertEqual(first["analysis"]["bootstrap"]["seed"], 1)
        self.assertEqual(second["analysis"]["threads"], 2)
        self.assertEqual(second["analysis"]["bootstrap"], {"n_resamples": 5, "seed": 99, "unit": "structure"})
        self.assertEqual(first["conventions"], second["conventions"])
        self.assertEqual(second["test_sets"][0]["path"], str(self.data / "test.xyz"))
        self.assertFalse((self.root / "batch comparisons").exists())

    def test_successful_sequence_preserves_frozen_configs_and_separate_reports(self):
        path = self.write_config()
        original = path.read_bytes()
        entry, batch = self.modules()
        calls = []
        console = io.StringIO()
        with patch.object(batch, "run_core", side_effect=self.fake_runner(calls, mutate_source=path)), \
                contextlib.redirect_stdout(console):
            code = entry.main(["--config", str(path), "--execute"])
        self.assertEqual(code, 0, console.getvalue())
        self.assertEqual([item["id"] for item in calls], ["group_a", "group_b"])
        root, summary, rows = self.summary()
        self.assertEqual(summary["status"], "success")
        self.assertTrue(summary["sequential"])
        self.assertEqual(Path(summary["source_snapshot"]).read_bytes(), original)
        self.assertEqual(summary["source_sha256"], hashlib.sha256(original).hexdigest())
        self.assertNotEqual(path.read_bytes(), original)
        native_outputs = [Path(item["config"]["output_root"]) for item in calls]
        self.assertEqual(len(set(native_outputs)), 2)
        for item, row in zip(calls, summary["groups"]):
            self.assertTrue(item["config_path"].is_relative_to(root))
            self.assertTrue(item["config_path"].is_file())
            self.assertEqual(row["group_config_sha256"], hashlib.sha256(item["config_path"].read_bytes()).hexdigest())
            self.assertEqual(item["config"]["batch_origin"]["source_sha256"], summary["source_sha256"])
            self.assertTrue(Path(row["report"]).is_file())
            self.assertTrue(Path(row["log"]).is_file())
            self.assertEqual(row["return_code"], 0)
            self.assertFalse(item["plots"])
        self.assertEqual([row["return_code"] for row in rows], ["0", "0"])

    def test_default_continue_runs_failed_partial_and_successful_groups_in_order(self):
        config = copy.deepcopy(self.config)
        config.pop("continue_on_error")
        third = copy.deepcopy(config["groups"][0])
        third["id"] = "group_c"
        config["groups"].append(third)
        path = self.write_config(config)
        entry, batch = self.modules()
        calls = []
        outcomes = {"group_a": "failed", "group_b": "partial", "group_c": "success"}
        with patch.object(batch, "run_core", side_effect=self.fake_runner(calls, outcomes)), \
                contextlib.redirect_stdout(io.StringIO()):
            code = entry.main(["--config", str(path), "--execute"])
        self.assertEqual(code, 1)
        self.assertEqual([item["id"] for item in calls], ["group_a", "group_b", "group_c"])
        _, summary, rows = self.summary()
        self.assertTrue(summary["continue_on_error"])
        self.assertEqual(summary["status"], "partial")
        self.assertEqual([row["status"] for row in summary["groups"]], ["failed", "partial", "success"])
        self.assertEqual([row["return_code"] for row in rows], ["2", "1", "0"])
        self.assertIsNone(summary["groups"][0]["report"])
        self.assertTrue(summary["groups"][1]["report"])

    def test_continue_false_stops_before_later_group_but_records_it(self):
        config = copy.deepcopy(self.config)
        config["continue_on_error"] = False
        path = self.write_config(config)
        entry, batch = self.modules()
        calls = []
        with patch.object(batch, "run_core", side_effect=self.fake_runner(calls, {"group_a": "failed"})), \
                contextlib.redirect_stdout(io.StringIO()):
            code = entry.main(["--config", str(path), "--execute"])
        self.assertEqual(code, 1)
        self.assertEqual([item["id"] for item in calls], ["group_a"])
        _, summary, rows = self.summary()
        self.assertFalse(summary["continue_on_error"])
        self.assertEqual(summary["status"], "failed")
        self.assertEqual([row["status"] for row in summary["groups"]], ["failed", "not_run"])
        self.assertIsNone(summary["groups"][1]["return_code"])
        self.assertEqual(rows[1]["return_code"], "")
        self.assertTrue(Path(summary["groups"][1]["group_config"]).is_file())

    def test_interruption_stops_later_groups_even_when_continue_is_true(self):
        path = self.write_config()
        entry, batch = self.modules()
        calls = []
        failed_metadata = self.fake_runner(calls, {"group_a": "failed"})

        def interrupted(config_path, log_path, plots=False):
            failed_metadata(config_path, log_path, plots=plots)
            return -signal.SIGTERM, signal.SIGTERM

        with patch.object(batch, "run_core", side_effect=interrupted), contextlib.redirect_stdout(io.StringIO()):
            code = entry.main(["--config", str(path), "--execute"])
        self.assertEqual(code, 143)
        self.assertEqual([item["id"] for item in calls], ["group_a"])
        _, summary, rows = self.summary()
        self.assertTrue(summary["continue_on_error"])
        self.assertEqual(summary["status"], "interrupted")
        self.assertEqual([row["status"] for row in summary["groups"]], ["interrupted", "not_run"])
        self.assertEqual(rows[0]["return_code"], str(-signal.SIGTERM))
        self.assertIsNone(summary["groups"][1]["return_code"])

    def test_zero_exit_without_complete_report_evidence_is_failed(self):
        for missing in ("README_report.md", "prediction_report.json", "manifest.json"):
            with self.subTest(missing=missing):
                config = copy.deepcopy(self.config)
                config["groups"] = config["groups"][:1]
                directory = "artifact-check-" + missing.replace(".", "-")
                config["output_root"] = directory
                path = self.write_config(config)
                entry, batch = self.modules()
                calls = []
                successful_metadata = self.fake_runner(calls)

                def incomplete(config_path, log_path, plots=False):
                    result = successful_metadata(config_path, log_path, plots=plots)
                    native = Path(calls[-1]["config"]["output_root"]) / "FAKE_NATIVE_RUN"
                    (native / missing).unlink()
                    return result

                with patch.object(batch, "run_core", side_effect=incomplete), contextlib.redirect_stdout(io.StringIO()):
                    code = entry.main(["--config", str(path), "--execute"])
                self.assertEqual(code, 1)
                _, summary, rows = self.summary(directory)
                self.assertEqual(summary["status"], "failed")
                self.assertEqual(summary["groups"][0]["status"], "failed")
                self.assertEqual(rows[0]["return_code"], "0")

    def test_core_shell_style_cancel_exit_codes_are_reported_as_interruption(self):
        _, batch = self.modules()
        config_path = self.write_config()

        class FakeChild:
            pid = 43210

            def __init__(self, code):
                self.code = code

            def wait(self):
                return self.code

        for exit_code, expected_signal in ((130, signal.SIGINT), (143, signal.SIGTERM)):
            with self.subTest(exit_code=exit_code), \
                    patch.object(batch.subprocess, "Popen", return_value=FakeChild(exit_code)), \
                    patch.object(batch.signal, "signal", return_value=signal.SIG_DFL):
                result = batch.run_core(config_path, self.root / f"fake-{exit_code}.log")
                self.assertEqual(result, (exit_code, expected_signal))

    def test_init_batch_uses_template_never_overwrites_and_actions_are_exclusive(self):
        self.execute("--init-batch")
        path = self.root / "compare.yaml"
        original = path.read_bytes()
        self.assertEqual(original, (PROJECT / "batch.example.yaml").read_bytes())
        self.assertIn(b"groups", original)
        self.execute("--init-batch", success=False)
        self.assertEqual(path.read_bytes(), original)
        for conflicting in ("--execute", "--check", "--init"):
            self.execute("--init-batch", conflicting, success=False)
        self.assertFalse((self.root / "batch comparisons").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)

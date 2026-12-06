"""One-command comparison entry checks: temporary inputs, no model evaluation."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


PROJECT = Path(__file__).resolve().parents[1]
SHELL = PROJECT / "run_compare.sh"
ENTRY = PROJECT / "scripts" / "run_compare_job.py"


def frame(distance, source, seed):
    return ("2\nLattice=\"10 0 0 0 10 0 0 0 10\" "
            "Properties=species:S:1:pos:R:3:force:R:3 REF_energy=-1 "
            'REF_stress="0.01 0 0 0 0.01 0 0 0 0.01" '
            f'electronic_converged=T source_dir={source} gen_seed={seed}\n'
            "H 0 0 0 0 0 0\n"
            f"H {distance:.4f} 0 0 0 0 0\n")


class CompareJobEntryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="mlip comparison job ")
        self.root = Path(self.temporary.name)
        self.data = self.root / "inputs with spaces"
        self.data.mkdir()
        self.fake_packages = self.root / "mock_packages"
        calorine = self.fake_packages / "calorine"
        calorine.mkdir(parents=True)
        (calorine / "__init__.py").write_text("", encoding="utf-8")
        (calorine / "calculators.py").write_text(
            "class CPUNEP:\n    def __init__(self, path):\n        self.path = path\n", encoding="utf-8")
        metadata = self.fake_packages / "calorine-0.0.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text("Name: calorine\nVersion: 0.0\n", encoding="utf-8")
        frames = [frame(0.7 + i * 0.2, "train" + str(i), i + 1) for i in range(5)]
        (self.data / "train.xyz").write_text("".join(frames), encoding="utf-8")
        (self.data / "fit.xyz").write_text("".join(frames[:4]), encoding="utf-8")
        (self.data / "valid.xyz").write_text(frames[4], encoding="utf-8")
        (self.data / "test.xyz").write_text(frame(3.2, "test", 99), encoding="utf-8")
        (self.data / "split.csv").write_text("source_dir,role\n" + "".join(
            f"train{i},{'valid' if i == 4 else 'train'}\n" for i in range(5)), encoding="utf-8")
        (self.data / "model.txt").write_text("DUMMY MODEL; PREVIEW TESTS MUST NOT LOAD IT\n", encoding="utf-8")
        prefix = self.data.name + "/"
        self.config = {
            "output_root": "comparison results",
            "test_sets": [{"id": "unified", "label": "Unified test", "path": prefix + "test.xyz",
                           "kind": "external", "in_distribution_methods": []}],
            "methods": [{"id": "source_a", "label": "Declared source A", "aliases": [],
                         "train_sets": [{"N": 5, "path": prefix + "train.xyz", "fit_path": prefix + "fit.xyz",
                                         "valid_path": prefix + "valid.xyz", "split_record": prefix + "split.csv"}]}],
            "models": [{"id": "nep_n5", "type": "nep", "method": "source_a", "N": 5,
                        "seed": 7, "file": prefix + "model.txt", "backend": "calorine"}],
            "conventions": {"energy_key": "REF_energy", "forces_key": "force", "stress_key": "REF_stress",
                            "stress_unit": "eV/angstrom^3", "stress_sign": "tensile_positive",
                            "energy_reference": "absolute"},
            "analysis": {"threads": 1, "bootstrap": {"n_resamples": 5, "seed": 1, "unit": "structure"},
                         "generation_seed_key": "gen_seed", "near_duplicate": {"rmsd_threshold": 0.03,
                                                                                 "round_decimals": 6}},
        }

    def tearDown(self):
        self.temporary.cleanup()

    def write_config(self, config=None, folder=None):
        destination = (folder or self.root) / "compare.yaml"
        destination.write_text(json.dumps(self.config if config is None else config, indent=2), encoding="utf-8")
        return destination

    def execute(self, *arguments, shell=None, cwd=None, env=None, success=True):
        runtime = dict(os.environ)
        for name in ("MLIP_COMPARE_HOME", "MLIP_COMPARE_PYTHON"):
            runtime.pop(name, None)
        runtime.update(PYTHON_BIN=sys.executable, PYTHONDONTWRITEBYTECODE="1")
        runtime["PYTHONPATH"] = str(self.fake_packages) + os.pathsep + runtime.get("PYTHONPATH", "")
        runtime.update(env or {})
        result = subprocess.run(["bash", str(shell or SHELL), *map(str, arguments)],
                                cwd=cwd or self.root, env=runtime, text=True, capture_output=True, timeout=60)
        message = result.stdout + result.stderr
        if success:
            self.assertEqual(result.returncode, 0, message)
        else:
            self.assertNotEqual(result.returncode, 0, message)
        return message

    @staticmethod
    def load_entry():
        spec = importlib.util.spec_from_file_location("compare_job_entry_under_test", ENTRY)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_shell_is_plain_readable_and_help_has_public_options(self):
        content = SHELL.read_text(encoding="utf-8")
        self.assertTrue(content.startswith("#!/usr/bin/env bash\n"))
        self.assertNotIn("base64", content.lower())
        self.assertNotIn("zipfile", content.lower())
        self.assertNotIn("<<", content)
        self.assertNotIn(b"\r", SHELL.read_bytes())
        self.assertLess(SHELL.stat().st_size, 10000)
        message = self.execute("--help")
        self.assertIn("--execute", message)
        self.assertIn("--init", message)
        self.assertIn("--plots", message)

    def test_default_and_check_previews_do_not_modify_inputs_or_create_results(self):
        self.write_config()
        before = {path.name: path.read_bytes() for path in self.data.iterdir()}
        for arguments in ((), ("--check",), ("--dry-run",)):
            with self.subTest(arguments=arguments):
                message = self.execute(*arguments)
                self.assertIn("source_a", message)
                self.assertIn("nep_n5", message)
                self.assertIn(str(self.data / "model.txt"), message)
                self.assertIn(str(self.data / "test.xyz"), message)
                self.assertFalse((self.root / "comparison results").exists())
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.data.iterdir()})

    def test_config_paths_resolve_relative_to_its_directory(self):
        self.write_config()
        elsewhere = self.root / "another current directory"
        elsewhere.mkdir()
        self.execute("--config", self.root / "compare.yaml", "--check", cwd=elsewhere)
        self.assertFalse((self.root / "comparison results").exists())
        self.assertFalse((elsewhere / "comparison results").exists())

    def test_init_writes_template_without_overwriting(self):
        self.execute("--init")
        config = self.root / "compare.yaml"
        before = config.read_bytes()
        self.assertIn(b"model:", before)
        self.assertIn(b"test_set:", before)
        self.assertEqual(before, (PROJECT / "compare.simple.yaml").read_bytes())
        self.execute("--init", success=False)
        self.assertEqual(config.read_bytes(), before)

    def test_missing_configuration_explains_which_file_is_required(self):
        message = self.execute(success=False)
        self.assertIn("compare.yaml", message)
        self.assertFalse((self.root / "comparison results").exists())

    def test_exactly_one_unified_test_set_is_required(self):
        for tests in ([], [self.config["test_sets"][0],
                           {**self.config["test_sets"][0], "id": "second"}]):
            config = copy.deepcopy(self.config)
            config["test_sets"] = tests
            self.write_config(config)
            message = self.execute("--check", success=False)
            self.assertTrue("test" in message.lower(), message)
            self.assertFalse((self.root / "comparison results").exists())

    def test_explicit_output_root_is_required_and_input_directory_is_protected(self):
        config = copy.deepcopy(self.config)
        config.pop("output_root")
        self.write_config(config)
        message = self.execute("--check", success=False)
        self.assertIn("output_root", message)
        config = copy.deepcopy(self.config)
        converter = self.root / "not-executed-converter.py"
        converter.write_text("# No code should execute during preview\n", encoding="utf-8")
        config["vasp_to_train"] = converter.name
        config["conventions"]["vasp_energy_kind"] = "free"
        config["test_sets"][0]["path"] = self.data.name
        config["output_root"] = self.data.name + "/forbidden results"
        self.write_config(config)
        self.execute("--check", success=False)
        self.assertFalse((self.data / "forbidden results").exists())

    def test_unknown_backends_are_rejected_before_any_model_load(self):
        config = copy.deepcopy(self.config)
        config["models"][0]["backend"] = "unreviewed_backend"
        self.write_config(config)
        message = self.execute("--check", success=False)
        self.assertIn("backend", message.lower())
        self.assertIn("nep_n5", message)
        self.assertFalse((self.root / "comparison results").exists())

    def test_models_require_explicit_matching_method_and_training_size(self):
        for changed in ({"method": "missing_source"}, {"N": 37}):
            with self.subTest(changed=changed):
                config = copy.deepcopy(self.config)
                config["models"][0].update(changed)
                self.write_config(config)
                self.execute("--check", success=False)
                self.assertFalse((self.root / "comparison results").exists())

    def test_copied_shell_can_find_engine_through_explicit_home(self):
        self.write_config()
        local = self.root / SHELL.name
        shutil.copy2(SHELL, local)
        message = self.execute("--check", shell=local, env={"MLIP_COMPARE_HOME": str(PROJECT)})
        self.assertIn("nep_n5", message)
        self.assertFalse((self.root / "comparison results").exists())

    def test_copied_slurm_script_locates_central_engine_without_submitting(self):
        self.write_config()
        spool = self.root / "separate spool execution directory"
        spool.mkdir()
        script = spool / "slurm_script"
        shutil.copy2(PROJECT / "submit_compare.slurm", script)
        environment = {"SLURM_JOB_ID": "mock-112", "SLURM_SUBMIT_DIR": str(self.root)}
        message = self.execute("--help", shell=script, cwd=spool, env=environment, success=False)
        self.assertIn("MLIP_COMPARE_HOME", message)
        before = {path.name: path.read_bytes() for path in self.data.iterdir()}
        message = self.execute("--help", shell=script, cwd=spool,
                               env={**environment, "MLIP_COMPARE_HOME": str(PROJECT)})
        self.assertIn("--execute", message)
        self.assertIn("--config", message)
        self.assertNotIn("Job:", message)
        self.assertFalse((self.root / "comparison results").exists())
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.data.iterdir()})

    def test_slurm_threads_must_fit_cpu_allocation(self):
        entry = self.load_entry()
        allocation = {"SLURM_JOB_ID": "mock-333", "SLURM_CPUS_PER_TASK": "2",
                      "SLURM_NTASKS": "1", "SLURM_JOB_NUM_NODES": "1"}
        for threads in (1, 2):
            with self.subTest(threads=threads):
                config = copy.deepcopy(self.config)
                config["analysis"]["threads"] = threads
                path = self.write_config(config)
                with patch.dict(os.environ, allocation):
                    resolved = entry.validate_job(path)
                self.assertEqual(resolved["analysis"]["threads"], threads)
        config = copy.deepcopy(self.config)
        config["analysis"]["threads"] = 3
        path = self.write_config(config)
        with patch.dict(os.environ, allocation), self.assertRaisesRegex(entry.ConfigError, "Slurm CPU allocation"):
            entry.validate_job(path)
        self.assertFalse((self.root / "comparison results").exists())

    def test_slurm_multiple_nodes_or_tasks_are_rejected(self):
        entry = self.load_entry()
        path = self.write_config()
        allocation = {"SLURM_JOB_ID": "mock-334", "SLURM_CPUS_PER_TASK": "2",
                      "SLURM_NTASKS": "1", "SLURM_JOB_NUM_NODES": "1"}
        for changed in ({"SLURM_NTASKS": "2"}, {"SLURM_JOB_NUM_NODES": "2"}):
            with self.subTest(changed=changed), patch.dict(os.environ, {**allocation, **changed}), \
                    self.assertRaisesRegex(entry.ConfigError, "one node and one task"):
                entry.validate_job(path)
        self.assertFalse((self.root / "comparison results").exists())

    def test_core_arguments_keep_preview_explicit_execution_and_plot_choice_separate(self):
        config = self.write_config()
        entry = self.load_entry()
        for options, execute, no_plots in (([], False, True), (["--check"], False, True),
                                           (["--dry-run"], False, True), (["--execute"], True, True),
                                           (["--execute", "--plots"], True, False)):
            with self.subTest(options=options), patch.object(entry, "check_backends"), patch.object(entry.core_cli, "main", return_value=0) as core:
                self.assertEqual(entry.main(["--config", str(config), *options]), 0)
                arguments = core.call_args.args[0]
                self.assertEqual(arguments[0], "all")
                self.assertEqual(arguments[arguments.index("--config") + 1], str(config))
                self.assertEqual("--execute" in arguments, execute)
                self.assertEqual("--dry-run" in arguments, not execute)
                self.assertEqual("--no-plots" in arguments, no_plots)
        self.assertFalse((self.root / "comparison results").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)

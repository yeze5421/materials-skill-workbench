"""Portable Slurm-entry tests: preflight only, with no model/CUDA evaluation."""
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


PACKAGE = Path(__file__).resolve().parents[1]
ENTRY = PACKAGE / "submit_mace_sim.slurm"
ADAPTER_PATH = PACKAGE / "scripts" / "slurm_entry.py"
STRUCTURE = '''4
Lattice="3.6 0 0 0 3.6 0 0 0 3.6" Properties=species:S:1:pos:R:3 pbc="T T T"
Cu 0.0 0.0 0.0
Cu 0.0 1.8 1.8
Cu 1.8 0.0 1.8
Cu 1.8 1.8 0.0
'''


class StandaloneEntryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="mace sim isolated ")
        self.root = Path(self.temporary.name)
        self.job = self.root / "arbitrary material job"
        self.job.mkdir()
        self.script = self.job / ENTRY.name
        shutil.copy2(ENTRY, self.script)
        (self.job / "atoms.extxyz").write_text(STRUCTURE, encoding="utf-8")
        self.config = {
            "schema_version": 1, "name": "entry-test",
            "structure": {"file": "atoms.extxyz"},
            "model": {"family": "mp", "name": "small", "trusted": True},
            "run": {"mode": "single_point"},
            "runtime": {"device": "cpu", "threads": 2, "output_root": "runs"},
        }

    def tearDown(self):
        self.temporary.cleanup()

    def write_config(self, config=None, folder=None):
        target = (folder or self.job) / "config.json"
        target.write_text(json.dumps(config or self.config, indent=2), encoding="utf-8")
        return target

    def execute(self, *arguments, cwd=None, script=None, env=None, expected=0):
        runtime = dict(os.environ)
        for name in tuple(runtime):
            if name.startswith("SLURM_") or name in ("MACE_SIM_CPUS", "MLIP_CPUS"):
                runtime.pop(name, None)
        runtime.update(PYTHON_BIN=sys.executable, MACE_PYTHON=sys.executable)
        runtime.update(env or {})
        result = subprocess.run(["bash", str(script or self.script), *map(str, arguments)],
                                cwd=cwd or self.job, env=runtime, text=True,
                                capture_output=True, timeout=45)
        message = result.stdout + result.stderr
        if expected == 0:
            self.assertEqual(result.returncode, 0, message)
        elif expected is None:
            self.assertNotEqual(result.returncode, 0, message)
        else:
            self.assertEqual(result.returncode, expected, message)
        return result, message

    def test_init_generates_config_and_never_overwrites(self):
        self.execute("--init")
        config = self.job / "config.json"
        parsed = json.loads(config.read_text(encoding="utf-8"))
        self.assertEqual(parsed["schema_version"], 1)
        self.assertIn("structure", parsed)
        self.assertIn("model", parsed)
        self.assertIn("run", parsed)
        original = config.read_bytes()
        self.execute("--init", expected=None)
        self.assertEqual(config.read_bytes(), original)
        self.assertFalse((self.job / "runs").exists())

    def test_isolated_check_preserves_input_and_creates_no_results(self):
        self.write_config()
        original = (self.job / "atoms.extxyz").read_bytes()
        config_before = (self.job / "config.json").read_bytes()
        _, message = self.execute("--check")
        self.assertIn("4", message)
        self.assertIn("Cu", message)
        self.assertFalse((self.job / "runs").exists())
        self.assertEqual((self.job / "atoms.extxyz").read_bytes(), original)
        self.assertEqual((self.job / "config.json").read_bytes(), config_before)
        self.assertEqual(set(p.name for p in self.job.iterdir()),
                         {ENTRY.name, "atoms.extxyz", "config.json"})

    def test_relative_paths_follow_config_directory(self):
        config_folder = self.job / "nested config"
        config_folder.mkdir()
        (config_folder / "atoms.extxyz").write_text(STRUCTURE, encoding="utf-8")
        self.write_config(folder=config_folder)
        (self.job / "atoms.extxyz").unlink()
        self.execute("--config", config_folder / "config.json", "--check")
        self.assertFalse((config_folder / "runs").exists())

    def test_unknown_keys_and_missing_structures_rejected_without_output(self):
        invalid = copy.deepcopy(self.config)
        invalid["run"]["typo_steps"] = 4
        self.write_config(invalid)
        _, message = self.execute("--check", expected=None)
        self.assertIn("Unknown", message)
        self.assertFalse((self.job / "runs").exists())
        invalid = copy.deepcopy(self.config)
        invalid["structure"]["file"] = "missing.extxyz"
        self.write_config(invalid)
        _, message = self.execute("--check", expected=None)
        self.assertIn("missing.extxyz", message)
        self.assertFalse((self.job / "runs").exists())

    def test_missing_configuration_explains_error(self):
        _, message = self.execute("--check", expected=None)
        self.assertIn("config.json", message)
        self.assertFalse((self.job / "runs").exists())

    def test_background_option_is_not_accepted(self):
        self.write_config()
        _, message = self.execute("--background", expected=None)
        self.assertIn("--background", message)
        self.assertFalse((self.job / "runs").exists())

    def test_help_and_lf(self):
        _, message = self.execute("--help")
        self.assertIn(ENTRY.name, message)
        self.assertIn("--config", message)
        self.assertNotIn(b"\r", self.script.read_bytes())

    def test_spool_copy_uses_submission_directory_and_allocated_cpus(self):
        self.write_config()
        spool = self.root / "slurm spool"
        spool.mkdir()
        spooled = spool / "slurm_script"
        shutil.copy2(self.script, spooled)
        self.script.unlink()
        bin_folder = self.root / "fake bin"
        bin_folder.mkdir()
        capture = self.root / "srun.json"
        stub = bin_folder / "srun"
        stub.write_text("#!" + sys.executable + "\n" + '''import json, os, sys
args = sys.argv[1:]
with open(os.environ["SRUN_CAPTURE"], "w") as handle:
    json.dump({"argv": args, "cwd": os.getcwd(),
               "cuda": os.environ.get("CUDA_VISIBLE_DEVICES")}, handle)
while args and args[0].startswith("-"):
    flag = args.pop(0)
    if flag in ("-N", "-n", "-c", "--nodes", "--ntasks", "--cpus-per-task", "--gres"):
        args.pop(0)
os.execvp(args[0], args)
''', encoding="utf-8")
        stub.chmod(0o755)
        _, message = self.execute("--check", script=spooled, cwd=spool, env={
            "SLURM_JOB_ID": "890123", "SLURM_SUBMIT_DIR": str(self.job),
            "SLURM_CPUS_PER_TASK": "8", "SLURM_NTASKS": "1",
            "SLURM_JOB_NUM_NODES": "1", "CUDA_VISIBLE_DEVICES": "GPU-test-only",
            "SRUN_CAPTURE": str(capture),
            "PATH": str(bin_folder) + os.pathsep + os.environ.get("PATH", ""),
        })
        recorded = json.loads(capture.read_text(encoding="utf-8"))
        self.assertEqual(recorded["cwd"], str(self.job))
        self.assertEqual(recorded["cuda"], "GPU-test-only")
        arguments = recorded["argv"]
        self.assertTrue("--cpus-per-task=8" in arguments or
                        ("--cpus-per-task" in arguments and arguments[arguments.index("--cpus-per-task") + 1] == "8"))
        self.assertIn("8", message)
        self.assertFalse((self.job / "runs").exists())


class AdapterResourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("mace_sim_test_adapter", ADAPTER_PATH)
        cls.adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.adapter)

    def test_allocated_threads_follow_slurm_allocation(self):
        choose = self.adapter.allocated_threads
        self.assertEqual(choose(3, environ={}), 3)
        self.assertEqual(choose(3, explicit=5, environ={}), 5)
        allocation = {"SLURM_JOB_ID": "123", "SLURM_CPUS_PER_TASK": "8"}
        self.assertEqual(choose(64, environ=allocation), 8)
        self.assertEqual(choose(64, explicit=8, environ=allocation), 8)
        for env, override in ((allocation, 4),
                              ({**allocation, "SLURM_NTASKS": "2"}, None),
                              ({**allocation, "SLURM_JOB_NUM_NODES": "2"}, None),
                              ({**allocation, "SLURM_CPUS_PER_TASK": "0"}, None)):
            with self.subTest(env=env, override=override), self.assertRaises(ValueError):
                choose(2, explicit=override, environ=env)

    def test_slurm_lock_distinguishes_nodes_and_jobs_without_creating_paths(self):
        config = {"runtime": {"gpu_lock_file": None}}
        with tempfile.TemporaryDirectory(prefix="mace lock check ") as temporary:
            local_storage = Path(temporary) / "not yet created"
            env = {"SLURM_JOB_ID": "101", "SLURMD_NODENAME": "node-A",
                   "SLURM_TMPDIR": str(local_storage)}
            first = self.adapter.slurm_lock(config, env)
            other_node = self.adapter.slurm_lock(config, {**env, "SLURMD_NODENAME": "node-B"})
            other_job = self.adapter.slurm_lock(config, {**env, "SLURM_JOB_ID": "102"})
            self.assertEqual(len({first, other_node, other_job}), 3)
            self.assertTrue(Path(first).is_relative_to(local_storage))
            self.assertFalse(local_storage.exists())
            self.assertIsNone(self.adapter.slurm_lock(config, {}))
            explicit = {"runtime": {"gpu_lock_file": "/existing/shared.lock"}}
            self.assertEqual(self.adapter.slurm_lock(explicit, env), "/existing/shared.lock")
            self.assertIsNone(config["runtime"]["gpu_lock_file"])

    def test_foreground_wait_preserves_failure_and_forwards_termination(self):
        adapter = self.adapter

        class Child:
            def __init__(self, terminate=False):
                self.terminate = terminate
                self.waited = False
                self.signals = []

            def poll(self):
                return None

            def send_signal(self, signum):
                self.signals.append(signum)

            def wait(self):
                self.waited = True
                if self.terminate:
                    installed[adapter.signal.SIGTERM](adapter.signal.SIGTERM, None)
                return 2

        installed = {}
        restored = []

        def replace_signal(signum, handler):
            if callable(handler):
                installed[signum] = handler
            else:
                restored.append(signum)
            return "previous-handler"

        child = Child()
        with patch.object(adapter.signal, "signal", side_effect=replace_signal):
            self.assertEqual(adapter.wait_foreground(child), 2)
        self.assertTrue(child.waited)
        child = Child(terminate=True)
        with patch.object(adapter.signal, "signal", side_effect=replace_signal):
            self.assertEqual(adapter.wait_foreground(child), 128 + adapter.signal.SIGTERM)
        self.assertEqual(child.signals, [adapter.signal.SIGTERM])
        self.assertEqual(len(restored), 4)

    def test_worker_ignores_repeated_termination_while_saving_failure(self):
        adapter = self.adapter
        installed = {}

        def replace_signal(signum, handler):
            installed[signum] = handler

        def interrupted_worker(output):
            with self.assertRaises(InterruptedError):
                installed[adapter.signal.SIGTERM](adapter.signal.SIGTERM, None)
            self.assertEqual(installed[adapter.signal.SIGTERM], adapter.signal.SIG_IGN)
            self.assertEqual(installed[adapter.signal.SIGINT], adapter.signal.SIG_IGN)
            return 1

        with patch.object(adapter.signal, 'signal', side_effect=replace_signal), \
                patch.object(adapter.runner, 'worker', side_effect=interrupted_worker), \
                patch.object(adapter.runner, 'calculate'):
            self.assertEqual(adapter.run_worker(Path('/unused-test-output')), 1)

    def test_launch_snapshots_are_persistent_and_waits_for_worker_failure(self):
        adapter = self.adapter

        class FakeChild:
            pid = 43210
            waited = False

            def wait(self):
                self.waited = True
                return 2

        with tempfile.TemporaryDirectory(prefix="mace mock launch ") as temporary:
            root = Path(temporary)
            (root / "atoms.extxyz").write_text(STRUCTURE, encoding="utf-8")
            config = root / "config.json"
            config.write_text(json.dumps({
                "name": "mock-worker", "structure": {"file": "atoms.extxyz"},
                "model": {"family": "mp", "name": "small", "trusted": True},
                "run": {"mode": "single_point"},
                "runtime": {"device": "cpu", "threads": 3, "output_root": "runs"},
            }), encoding="utf-8")
            child = FakeChild()
            with patch.dict(os.environ, {}, clear=True), \
                    patch.object(adapter.subprocess, "Popen", return_value=child) as launched:
                code = adapter.main(["--config", str(config)])
            self.assertEqual(code, 2)
            self.assertTrue(child.waited)
            output = (root / "runs" / "latest").resolve()
            call = launched.call_args
            command = call.args[0]
            self.assertEqual(Path(command[2]), output / "slurm_entry.snapshot.py")
            self.assertEqual(command[-2:], ["--worker", str(output)])
            self.assertTrue((output / "slurm_entry.snapshot.py").is_file())
            self.assertTrue((output / "run_mace.snapshot.py").is_file())
            self.assertEqual((output / "source/config.original.json").read_bytes(), config.read_bytes())
            self.assertEqual((output / "source/input/atoms.extxyz").read_text(), STRUCTURE)
            resolved = json.loads((output / "config.resolved.json").read_text())
            self.assertEqual(resolved["runtime"]["threads"], 3)
            self.assertEqual(call.kwargs["env"]["OMP_NUM_THREADS"], "3")
            self.assertTrue(call.kwargs["pass_fds"])
            self.assertNotIn("start_new_session", call.kwargs)


if __name__ == "__main__":
    unittest.main(verbosity=2)

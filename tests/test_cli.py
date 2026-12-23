import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tests.check_results import ALGORITHMS, TIMES, validate_series


ROOT = Path(__file__).resolve().parents[1]


def _read_runs(directory):
    with (directory / "runs.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _run_cli(program, *arguments, timeout=60):
    command = [sys.executable, "-B", "-X", "utf8", str(ROOT / "src" / program),
               *map(str, arguments)]
    return subprocess.run(command, cwd=ROOT, capture_output=True, encoding="utf-8",
                          errors="replace", timeout=timeout, check=False)


def _local_arguments(directory, algorithms, **changes):
    options = {
        "nodes": 8,
        "down": 0,
        "loss": 0,
        "fanout": 7,
        "interval_ms": 40,
        "group_size": 3,
        "delay_ms": 0,
        "seconds": 0.4,
        "repeat": 1,
        "seed": 42,
        **changes,
    }
    return [
        *(f"--{name.replace('_', '-')}={value}" for name, value in options.items()),
        "--results", directory,
        "--algorithms", *algorithms,
    ]


class LocalSeriesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.results = Path(temporary.name) / "results"

    def run_series(self, algorithms, **changes):
        previous = set(self.results.glob("*/runs.csv"))
        arguments = _local_arguments(self.results, algorithms, **changes)
        process = _run_cli("lab.py", "local", *arguments)
        context = f"{process.args!r}\nstdout:\n{process.stdout}\nstderr:\n{process.stderr}"
        self.assertEqual(process.returncode, 0, context)
        self.assertEqual(len(set(self.results.glob("*/runs.csv")) - previous), 1, context)
        runs_path, = set(self.results.glob("*/runs.csv")) - previous
        series = runs_path.parent
        checked = validate_series(series)
        self.assertEqual(checked.issues, [], f"{context}\n" + "\n".join(checked.issues))
        return series, _read_runs(series)

    def test_all_strategies_share_failure_set_and_complete_delivery(self):
        series, runs = self.run_series(ALGORITHMS, down=2, repeat=2)
        expected_trials = {(algorithm, seed) for algorithm in ALGORITHMS for seed in (42, 43)}
        actual_trials = {(row["algorithm"], int(row["seed"])) for row in runs}
        self.assertEqual(actual_trials, expected_trials)
        self.assertEqual(len(runs), len(expected_trials))

        with (series / "nodes.jsonl").open(encoding="utf-8-sig") as stream:
            reports = [json.loads(line) for line in stream]
        self.assertEqual(len(reports), 8 * len(runs))
        for row in runs:
            with self.subTest(algorithm=row["algorithm"], seed=row["seed"]):
                self.assertEqual(row["groups"], "emulated")
                self.assertEqual((int(row["available"]), int(row["delivered"])), (5, 5))
                self.assertEqual(float(row["coverage_pct"]), 100)
                self.assertTrue(all(row[name] != "" for name in TIMES))
                if row["algorithm"] in ("singlecast", "multicast", "broadcast"):
                    self.assertEqual(int(row["source_sent"]), 7)
                    self.assertEqual(int(row["sent"]), 7)
                    self.assertEqual(int(row["queries"]), 0)
                    self.assertEqual(int(row["bytes_sent"]), 7 * 128)
                if row["algorithm"] == "pull":
                    self.assertGreater(int(row["queries"]), 0)

        preserved = {name: (series / name).read_bytes() for name in (
            "config.json", "nodes.jsonl", "runs.csv", "summary.csv",
        )}
        rebuilt = _run_cli("curves.py", series, "--step-ms=37")
        self.assertEqual(rebuilt.returncode, 0, rebuilt.stderr)
        checked = validate_series(series)
        self.assertEqual(checked.issues, [])
        self.assertEqual(checked.curve_points, len(runs) * 12)
        for name, previous in preserved.items():
            self.assertEqual((series / name).read_bytes(), previous, name)

    def test_total_loss_for_data_and_queries(self):
        _, runs = self.run_series(ALGORITHMS, loss=1)
        self.assertEqual({row["algorithm"] for row in runs}, set(ALGORITHMS))
        self.assertEqual(len(runs), len(ALGORITHMS))
        for row in runs:
            with self.subTest(algorithm=row["algorithm"]):
                self.assertEqual(int(row["available"]), 7)
                self.assertEqual(int(row["delivered"]), 0)
                self.assertEqual(float(row["coverage_pct"]), 0)
                self.assertTrue(all(row[name] == "" for name in TIMES))
                self.assertGreater(int(row["dropped"]), 0)
                self.assertEqual(int(row["duplicates"]), 0)
                if row["algorithm"] == "pull":
                    self.assertEqual(int(row["source_sent"]), 0)
                    self.assertEqual(int(row["sent"]), int(row["queries"]))
                    self.assertGreater(int(row["queries"]), 0)
                    self.assertGreater(int(row["dropped"]), 0)

    def test_delay_is_included_in_first_delivery_time(self):
        series, runs = self.run_series(("singlecast",), delay_ms=65)
        row, = runs
        self.assertEqual(int(row["delivered"]), 7)
        with (series / "nodes.jsonl").open(encoding="utf-8-sig") as stream:
            reports = [json.loads(line) for line in stream]
        receiver_times = [report["first_ms"] for report in reports if report["node_id"] != 0]
        self.assertEqual(len(receiver_times), 7)
        for first_ms in receiver_times:
            self.assertGreaterEqual(first_ms, 65)
            self.assertLess(first_ms, 400)

    def test_expired_delayed_packets_and_series_retention(self):
        args = {"delay_ms": 350, "seconds": 0.12, "repeat": 2}
        previous, initial_runs = self.run_series(("singlecast",), **args)
        saved = {file.name: file.read_bytes() for file in previous.iterdir() if file.is_file()}
        current, subsequent_runs = self.run_series(("singlecast",), **args)
        self.assertNotEqual(previous, current)
        for name, content in saved.items():
            self.assertEqual((previous / name).read_bytes(), content, name)
        all_runs = initial_runs + subsequent_runs
        self.assertEqual(len(all_runs), 4)
        self.assertEqual(len({row["trial_id"] for row in all_runs}), 4)
        for row in all_runs:
            with self.subTest(trial_id=row["trial_id"]):
                self.assertEqual(int(row["delivered"]), 0)
                self.assertEqual(int(row["dropped"]), 0)
                self.assertTrue(all(row[name] == "" for name in TIMES))


class CliValidationTests(unittest.TestCase):
    def test_local_rejects_invalid_parameters_before_creating_results(self):
        cases = (
            ("nodes", 1),
            ("down", -1),
            ("down", 7),
            ("fanout", 0),
            ("fanout", 8),
            ("loss", -0.01),
            ("loss", 1.01),
            ("loss", "nan"),
            ("loss", "inf"),
            ("interval_ms", 0),
            ("interval_ms", "inf"),
            ("seconds", 0),
            ("seconds", "nan"),
            ("seconds", "-inf"),
            ("group_size", 0),
            ("delay_ms", -0.1),
            ("delay_ms", "inf"),
            ("repeat", 0),
            ("step_ms", 0),
            ("step_ms", "nan"),
        )
        with tempfile.TemporaryDirectory() as temporary:
            results = Path(temporary) / "results"
            for name, value in cases:
                with self.subTest(option=name, value=value):
                    arguments = _local_arguments(results, ("singlecast",), **{name: value})
                    process = _run_cli("lab.py", "local", *arguments, timeout=10)
                    message = f"{process.args!r}\n{process.stdout}\n{process.stderr}"
                    self.assertNotEqual(process.returncode, 0, message)
                    self.assertIn(name.replace("_", "-"), process.stderr.lower(), message)
                    self.assertNotIn("Traceback", process.stderr, message)
                    self.assertEqual(list(results.glob("*/runs.csv")), [])

    def test_local_rejects_unknown_algorithm_and_group_mode_override(self):
        with tempfile.TemporaryDirectory() as temporary:
            results = Path(temporary) / "results"
            for algorithms, extra, text in (
                (("not_an_algorithm",), (), "not_an_algorithm"),
                (("singlecast",), ("--groups", "native"), "--groups"),
            ):
                with self.subTest(algorithms=algorithms, extra=extra):
                    arguments = _local_arguments(results, algorithms)
                    process = _run_cli("lab.py", "local", *arguments, *extra, timeout=10)
                    self.assertNotEqual(process.returncode, 0, process.stdout)
                    self.assertIn(text, process.stderr)
                    self.assertNotIn("Traceback", process.stderr)
                    self.assertEqual(list(results.glob("*/runs.csv")), [])

    def test_curves_rejects_non_positive_and_non_finite_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            for value in ("0", "-1", "nan", "inf"):
                with self.subTest(step_ms=value):
                    process = _run_cli("curves.py", temporary, f"--step-ms={value}", timeout=10)
                    self.assertNotEqual(process.returncode, 0, process.stdout)
                    self.assertIn("step", process.stderr.lower())
                    self.assertNotIn("Traceback", process.stderr)

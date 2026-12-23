import csv
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean, median
import tempfile
import unittest

from tests.check_results import CURVE_FIELDS, RUN_FIELDS, SUMMARY_FIELDS, validate_series


@dataclass(frozen=True)
class Run:
    algorithm: str
    seed: int
    source_sent: int
    delivered: int
    t50_ms: float | None
    t95_ms: float | None
    t99_ms: float | None
    t100_ms: float | None


def _write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_reports(path, reports):
    with path.open("w", encoding="utf-8") as stream:
        for report in reports:
            stream.write(json.dumps(report) + "\n")


def _read_reports(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


class ResultCheckerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def write_fixture(self, runs, *, groups="emulated", loss=0.1, down=10):
        algorithms = list(dict.fromkeys(run.algorithm for run in runs))
        config = {
            "nodes": 101,
            "down": down,
            "loss": loss,
            "group_size": 10,
            "groups": groups,
            "seconds": 0.125,
            "algorithms": algorithms,
            "valid_runs": len(runs),
        }
        (self.directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
        reports = []
        run_rows = []
        curve_rows = []
        available = 100 - down
        for trial_id, run in enumerate(runs, 123):
            for node_id in range(101):
                sent = run.source_sent if node_id == 0 else 0
                first_ms = node_id if 1 <= node_id <= run.delivered else None
                reports.append({
                    "trial_id": trial_id,
                    "node_id": node_id,
                    "down": node_id > available,
                    "first_ms": first_ms,
                    "sent": sent,
                    "queries": 0,
                    "bytes_sent": sent * 128,
                    "duplicates": 0,
                    "dropped": int(run.delivered < node_id <= available and loss > 0),
                    "socket_errors": 0,
                })
            run_rows.append({
                "trial_id": trial_id,
                "algorithm": run.algorithm,
                "groups": groups,
                "nodes": 101,
                "loss": loss,
                "down": down,
                "seed": run.seed,
                "seconds": 0.125,
                "available": available,
                "delivered": run.delivered,
                "coverage_pct": run.delivered * 100 / available,
                "t50_ms": run.t50_ms,
                "t95_ms": run.t95_ms,
                "t99_ms": run.t99_ms,
                "t100_ms": run.t100_ms,
                "source_sent": run.source_sent,
                "sent": run.source_sent,
                "queries": 0,
                "bytes_sent": run.source_sent * 128,
                "duplicates": 0,
                "dropped": available - run.delivered if loss else 0,
                "socket_errors": 0,
            })
            for time_ms in (0, 25, 50, 75, 100, 125):
                curve_rows.append({
                    "trial_id": trial_id,
                    "algorithm": run.algorithm,
                    "time_ms": time_ms,
                    "coverage_pct": min(run.delivered, time_ms) * 100 / available,
                })
        _write_reports(self.directory / "nodes.jsonl", reports)
        _write_csv(self.directory / "runs.csv", RUN_FIELDS, run_rows)
        _write_csv(self.directory / "curves.csv", CURVE_FIELDS, curve_rows)
        summary = []
        for algorithm in algorithms:
            trial_rows = [row for row in run_rows if row["algorithm"] == algorithm]
            row = {
                "algorithm": algorithm,
                "groups": groups,
                "nodes": 101,
                "loss": loss,
                "down": down,
                "available": available,
                "valid_runs": len(trial_rows),
            }
            t95_reached = sum(item["t95_ms"] is not None for item in trial_rows)
            row["t95_reached"] = t95_reached
            row["t95_success_rate"] = t95_reached / len(trial_rows)
            row["t100_reached"] = sum(item["t100_ms"] is not None for item in trial_rows)
            for name in ("t50_ms", "t95_ms", "t99_ms", "t100_ms"):
                samples = [item[name] for item in trial_rows if item[name] is not None]
                row[f"median_{name}"] = median(samples) if samples else None
            for name in ("delivered", "coverage_pct", "source_sent", "sent", "queries",
                         "bytes_sent", "duplicates", "dropped", "socket_errors"):
                row[f"mean_{name}"] = mean(item[name] for item in trial_rows)
            summary.append(row)
        _write_csv(self.directory / "summary.csv", SUMMARY_FIELDS, summary)

    def test_t95_uses_86th_of_90_available_receivers(self):
        self.write_fixture([
            Run("singlecast", 42, 100, 85, 45, None, None, None),
            Run("singlecast", 43, 100, 86, 45, 86, None, None),
        ])
        checked = validate_series(self.directory)
        self.assertEqual(checked.issues, [])
        self.assertEqual((checked.trials, checked.node_reports, checked.curve_points), (2, 202, 12))

        path = self.directory / "runs.csv"
        runs = _read_csv(path)
        runs[0]["t95_ms"] = 85
        runs[1]["available"] = 100
        runs[1]["t95_ms"] = 85
        _write_csv(path, RUN_FIELDS, runs)
        self.assertEqual(validate_series(self.directory).issues, [
            "trial 123 t95_ms: expected None, got 85.0",
            "trial 124 available: expected 90, got 100",
            "trial 124 t95_ms: expected 86.0, got 85.0",
        ])

    def test_native_source_sends_are_100_10_and_1(self):
        self.write_fixture([
            Run("singlecast", 42, 100, 100, 50, 95, 99, 100),
            Run("multicast", 42, 10, 100, 50, 95, 99, 100),
            Run("broadcast", 42, 1, 100, 50, 95, 99, 100),
        ], groups="native", loss=0, down=0)
        checked = validate_series(self.directory, require_native_delivery=True)
        self.assertEqual(checked.issues, [])
        self.assertEqual(checked.notices, [])

    def test_native_missing_recipients_can_be_checked_strictly(self):
        self.write_fixture([
            Run("multicast", 42, 11, 90, 50, None, None, None),
        ], groups="native", loss=0, down=0)
        checked = validate_series(self.directory)
        self.assertEqual(checked.issues, ["trial 123 native multicast source_sent: expected 10, got 11"])
        self.assertEqual(checked.notices, [
            "trial 123 native multicast: 90/100 deliveries, missing receiver IDs 91..100, "
            "affected multicast groups [10]",
        ])
        strict = validate_series(self.directory, require_native_delivery=True)
        self.assertEqual(strict.issues, checked.issues + checked.notices)
        self.assertEqual(strict.notices, [])

    def test_total_loss_has_zero_coverage_and_no_thresholds(self):
        self.write_fixture([Run("singlecast", 42, 100, 0, None, None, None, None)], loss=1)
        checked = validate_series(self.directory)
        self.assertEqual(checked.issues, [])

        self.write_fixture([Run("singlecast", 42, 100, 1, None, None, None, None)], loss=1)
        self.assertEqual(validate_series(self.directory).issues, [
            "trial 123 delivered at loss=1: expected 0, got 1",
        ])

    def test_catches_counter_and_curve_discrepancies(self):
        self.write_fixture([Run("singlecast", 42, 100, 85, 45, None, None, None)])
        path = self.directory / "runs.csv"
        runs = _read_csv(path)
        runs[0]["bytes_sent"] = 12_801
        runs[0]["dropped"] = 8
        _write_csv(path, RUN_FIELDS, runs)
        path = self.directory / "curves.csv"
        curves = _read_csv(path)
        curves[1]["coverage_pct"] = 100
        _write_csv(path, CURVE_FIELDS, curves)
        issues = validate_series(self.directory).issues
        self.assertIn("trial 123 bytes_sent: expected 12800, got 12801", issues)
        self.assertIn("trial 123 dropped: expected 5, got 8", issues)
        self.assertTrue(any("coverage_pct at 25 ms" in issue for issue in issues))

    def test_summary_excludes_missing_t95_from_median_and_includes_it_in_denominator(self):
        self.write_fixture([
            Run("singlecast", 42, 100, 85, 45, None, None, None),
            Run("singlecast", 43, 100, 86, 45, 86, None, None),
        ])
        path = self.directory / "summary.csv"
        rows = _read_csv(path)
        rows[0]["t95_success_rate"] = 1
        rows[0]["median_t95_ms"] = 85
        rows[0]["mean_delivered"] = 86
        _write_csv(path, SUMMARY_FIELDS, rows)
        self.assertEqual(validate_series(self.directory).issues, [
            "summary.csv singlecast t95_success_rate: expected 0.5, got 1.0",
            "summary.csv singlecast median_t95_ms: expected 86.0, got 85.0",
            "summary.csv singlecast mean_delivered: expected 85.5, got 86.0",
        ])

    def test_catches_duplicate_reports_missing_nodes_and_expired_delivery(self):
        self.write_fixture([Run("singlecast", 42, 100, 85, 45, None, None, None)])
        path = self.directory / "nodes.jsonl"
        reports = _read_reports(path)
        reports[1]["first_ms"] = 125
        reports[2] = reports[1].copy()
        _write_reports(path, reports)
        issues = validate_series(self.directory).issues
        self.assertIn("nodes.jsonl:3: duplicate node 1 in trial 123", issues)
        self.assertIn("trial 123: missing nodes [2], unexpected nodes []", issues)
        self.assertIn("trial 123 node 1: first_ms 125.0 outside the trial window", issues)

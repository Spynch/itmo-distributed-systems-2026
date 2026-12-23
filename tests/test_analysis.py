"""Batch launch, analysis separation and published measurements."""

import csv
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from scripts import matrix, plot
from tests.check_results import ALGORITHMS, validate_series


ROOT = Path(__file__).resolve().parents[1]


class AnalysisTests(unittest.TestCase):
    def test_planned_matrix_and_smoke_test_use_separate_sizes(self):
        for args, count in (([], 2310), (["--quick"], 14)):
            with self.subTest(args=args), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(matrix.main(["--dry-run", *args]), 0)
                self.assertIn(f"planned_trials={count}", output.getvalue())

    def test_matrix_rejects_repeated_algorithms_and_scenarios_before_launch(self):
        for args in (["--algorithms", "pull", "pull"], ["--scenarios", "baseline", "baseline"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()):
                self.assertEqual(matrix.main(["--dry-run", *args]), 2)

    def test_native_arp_modes_and_unknown_pilot_series_stay_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index, arp in enumerate([True, True, False, None, None]):
                root = Path(tmp) / f"series-{index}"
                root.mkdir()
                config = {} if arp is None else {"static_arp": arp}
                (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
                (root / "runs.csv").write_text(
                    "trial_id,algorithm,groups,nodes,seconds,loss,down,available,delivered,coverage_pct\n"
                    f"{index+1},push,native,101,0.6,0,0,100,100,100\n", encoding="utf-8")
            trials = plot.load_trials(Path(tmp))
            self.assertEqual(len(trials), 5)
            self.assertEqual(len({t.cohort for t in trials}), 4)
            self.assertEqual(len({t.cohort.slug() for t in trials}), 4)

    def test_gallery_pairs_mean_count_with_mean_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "runs.csv").write_text(
                "trial_id,algorithm,groups,nodes,seconds,loss,down,available,delivered,coverage_pct\n"
                "1,push,native,101,1,0,0,100,100,100\n"
                "2,push,native,101,1,0,0,100,100,100\n"
                "3,push,native,101,1,0,0,100,40,40\n", encoding="utf-8")
            trials = plot.load_trials(root)
            key = trials[0].cohort
            summary = plot.aggregate_cohort(key, trials)
            self.assertEqual(summary[0].coverage_median, 100)
            plot.write_cohort_html(root / "index.html", key, [], summary, 1)
            self.assertIn("80.00/100 (80.00%)", (root / "index.html").read_text(encoding="utf-8"))

    def test_archived_node_reports_reproduce_published_trials(self):
        study = ROOT / "research"
        with (study / "runs.csv").open(newline="", encoding="utf-8") as file:
            published = list(csv.DictReader(file))
        self.assertEqual(len(published), 2310)
        self.assertEqual(len({r["trial_id"] for r in published}), len(published))
        runs = []
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(study / "measurements.zip") as archive:
            roots = {Path(name).parts[0] for name in archive.namelist()}
            self.assertEqual(len(roots), 11)
            for series in sorted(roots):
                self.assertRegex(series, r"^series-[a-zA-Z0-9.\-]+$")
                for file in ("config.json", "nodes.jsonl", "runs.csv", "summary.csv", "curves.csv",
                             "diagnostics.jsonl", "errors.jsonl"):
                    archive.extract(f"{series}/{file}", tmp)
                folder = Path(tmp) / series
                check = validate_series(folder, require_native_delivery=True)
                self.assertEqual(check.issues, [], series)
                self.assertEqual((check.trials, check.node_reports, check.curve_points), (210, 21210, 3360))
                with (folder / "runs.csv").open(newline="", encoding="utf-8") as file:
                    measurements = list(csv.DictReader(file))
                self.assertEqual({(r["algorithm"], int(r["seed"])) for r in measurements},
                                 {(a, seed) for a in ALGORITHMS for seed in range(42, 72)})
                runs.extend(measurements)
        self.assertEqual(sorted(runs, key=lambda r: r["trial_id"]),
                         sorted(published, key=lambda r: r["trial_id"]))

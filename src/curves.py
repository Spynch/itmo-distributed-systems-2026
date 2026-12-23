"""Rebuild coverage curves from exported per-node timestamps."""

import argparse
import csv
import json
import math
import sys
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "src"

from .metrics import delivery_times

CURVE_FIELDS = ("trial_id", "algorithm", "time_ms", "coverage_pct")


def curve_rows(run: dict, reports: list[dict], step_ms: float) -> Iterator[dict]:
    seconds = float(run["seconds"])
    available = int(run["available"])
    times = delivery_times(reports, seconds)
    window_ms = seconds * 1000
    sample = 0
    time_ms = 0.0
    while True:
        yield {
            "trial_id": run["trial_id"], "algorithm": run["algorithm"], "time_ms": time_ms,
            "coverage_pct": 100 * bisect_right(times, time_ms) / available,
        }
        if time_ms == window_ms:
            return
        sample += 1
        time_ms = min(sample * step_ms, window_ms)


def rebuild(directory: Path, step_ms: float) -> None:
    metadata = directory / "config.json"
    if metadata.is_file() and json.loads(metadata.read_text(encoding="utf-8")).get("status") == "running":
        raise ValueError(f"series {directory} is still marked as running")
    reports = defaultdict(list)
    with (directory / "nodes.jsonl").open(encoding="utf-8") as source:
        for line in source:
            node = json.loads(line)
            reports[str(node["trial_id"])].append(node)

    temporary = None
    try:
        with (directory / "runs.csv").open(encoding="utf-8", newline="") as runs, NamedTemporaryFile(
            "w", encoding="utf-8", newline="", dir=directory, delete=False,
        ) as output:
            temporary = Path(output.name)
            writer = csv.DictWriter(output, CURVE_FIELDS)
            writer.writeheader()
            for run in csv.DictReader(runs):
                nodes = reports[run["trial_id"]]
                if len({node["node_id"] for node in nodes}) != len(nodes) or len(nodes) != int(run["nodes"]):
                    raise ValueError(f"incomplete node reports for trial {run['trial_id']}")
                writer.writerows(curve_rows(run, nodes, step_ms))
        temporary.replace(directory / "curves.csv")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="series directory or root containing series")
    parser.add_argument("--step-ms", type=float, default=25.0)
    args = parser.parse_args(argv)
    if not math.isfinite(args.step_ms) or args.step_ms <= 0:
        parser.error("--step-ms must be finite and positive")
    directories = sorted(file.parent for file in args.path.rglob("runs.csv") if (file.parent / "nodes.jsonl").is_file())
    if not directories:
        parser.error(f"no experiment series found under {args.path}")
    try:
        for directory in directories:
            rebuild(directory, args.step_ms)
            print(directory / "curves.csv")
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"curves: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

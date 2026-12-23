"""Recalculate the metrics of one series from its node reports.

Run from the repository root with: py tests/check_results.py PATH_TO_SERIES
"""

import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
from dataclasses import dataclass, field
from ipaddress import IPv4Address
import json
import math
from pathlib import Path
from statistics import median
import sys


ALGORITHMS = (
    "singlecast", "multicast", "broadcast", "push", "pull", "push_pull",
    "broadcast_pull",
)
COUNTERS = ("sent", "queries", "bytes_sent", "duplicates", "dropped", "socket_errors")
THRESHOLDS = (50, 95, 99, 100)
TIMES = tuple(f"t{threshold}_ms" for threshold in THRESHOLDS)
RUN_FIELDS = (
    "trial_id", "algorithm", "groups", "nodes", "loss", "down", "seed", "seconds",
    "available", "delivered", "coverage_pct", *TIMES, "source_sent", *COUNTERS,
)
CURVE_FIELDS = ("trial_id", "algorithm", "time_ms", "coverage_pct")
NODE_FIELDS = ("trial_id", "node_id", "down", "first_ms", *COUNTERS)
SUMMARY_MEANS = ("delivered", "coverage_pct", "source_sent", *COUNTERS)
SUMMARY_FIELDS = (
    "algorithm", "groups", "nodes", "loss", "down", "available", "valid_runs", "t95_reached",
    "t95_success_rate", "t100_reached", *(f"median_{name}" for name in TIMES),
    *(f"mean_{name}" for name in SUMMARY_MEANS),
)


@dataclass
class Validation:
    issues: list[str] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    trials: int = 0
    node_reports: int = 0
    curve_points: int = 0

    def compare(self, label, actual, expected):
        if isinstance(expected, float) and isinstance(actual, (int, float)):
            matches = math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-6)
        else:
            matches = actual == expected
        if not matches:
            self.issues.append(f"{label}: expected {expected!r}, got {actual!r}")


@dataclass
class RecomputedTrial:
    algorithm: str
    seed: int
    seconds: float
    times_ms: list[float]
    metrics: dict[str, int | float | None]


def _read_csv(path, required_fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        columns = rows.fieldnames or []
        missing = set(required_fields) - set(columns)
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        if len(set(columns)) != len(columns):
            raise ValueError(f"{path.name}: duplicate columns")
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"{path.name}:{rows.line_num}: wrong column count")
            yield row


def _integer(value, label):
    if type(value) not in (str, int):
        raise ValueError(f"{label}: expected an integer, got {value!r}")
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{label}: expected an integer, got {value!r}") from error


def _number(value, label):
    if type(value) not in (str, int, float):
        raise ValueError(f"{label}: expected a number, got {value!r}")
    try:
        number = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{label}: expected a number, got {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"{label}: expected a finite number, got {value!r}")
    return number


def _trial_id(value, label):
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError(f"{label}: invalid trial_id {value!r}")
    return str(value)


def _read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            label = f"{path.name}:{line_number}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{label}: {error.msg}") from error
            if not isinstance(record, dict):
                raise ValueError(f"{label}: expected a JSON object")
            yield label, record


def _reports_by_trial(path, check):
    reports = defaultdict(dict)
    for label, report in _read_jsonl(path):
        missing = set(NODE_FIELDS) - report.keys()
        if missing:
            raise ValueError(f"{label}: missing fields {sorted(missing)}")
        trial_id = _trial_id(report["trial_id"], label)
        node_id = _integer(report["node_id"], f"{label} node_id")
        if node_id in reports[trial_id]:
            check.issues.append(f"{label}: duplicate node {node_id} in trial {trial_id}")
            continue
        if type(report["down"]) is not bool:
            raise ValueError(f"{label}: down must be a JSON boolean")
        if report["first_ms"] is not None:
            report["first_ms"] = _number(report["first_ms"], f"{label} first_ms")
        for name in COUNTERS:
            report[name] = _integer(report[name], f"{label} {name}")
            if report[name] < 0:
                check.issues.append(f"{label}: negative {name}")
        reports[trial_id][node_id] = report
    return reports


def _threshold_times(times_ms, available):
    result = {}
    for threshold in THRESHOLDS:
        rank = (threshold * available + 99) // 100
        result[f"t{threshold}_ms"] = times_ms[rank - 1] if len(times_ms) >= rank else None
    return result


def _series_parameters(config):
    required = {"groups", "nodes", "loss", "down", "seconds", "algorithms", "group_size"}
    if missing := required - config.keys():
        raise ValueError(f"config.json: missing fields {sorted(missing)}")
    parameters = {
        "groups": config["groups"],
        "nodes": _integer(config["nodes"], "config.json nodes"),
        "loss": _number(config["loss"], "config.json loss"),
        "down": _integer(config["down"], "config.json down"),
        "seconds": _number(config["seconds"], "config.json seconds"),
        "group_size": _integer(config["group_size"], "config.json group_size"),
    }
    if parameters["groups"] not in ("native", "emulated"):
        raise ValueError("config.json: invalid group mode")
    if not 0 <= parameters["down"] <= parameters["nodes"] - 2:
        raise ValueError("config.json: invalid node and down counts")
    if (not 0 <= parameters["loss"] <= 1 or parameters["seconds"] <= 0
            or not math.isfinite(parameters["seconds"] * 1000)):
        raise ValueError("config.json: invalid loss or measurement window")
    algorithms = config["algorithms"]
    if (not isinstance(algorithms, list) or not algorithms
            or any(name not in ALGORITHMS for name in algorithms)
            or len(algorithms) != len(set(algorithms))):
        raise ValueError("config.json: expected a unique list of algorithms")
    if parameters["group_size"] < 1:
        raise ValueError("config.json: group_size must be positive")
    return parameters


def _format_ids(ids):
    if len(ids) > 1 and len(ids) == ids[-1] - ids[0] + 1:
        return f"{ids[0]}..{ids[-1]}"
    return str(ids)


def _recompute_trial(row, reports, config, failure_sets, check, require_native_delivery):
    trial_id = row["trial_id"]
    label = f"trial {trial_id}"
    algorithm = row["algorithm"]
    groups = row["groups"]
    nodes = _integer(row["nodes"], f"{label} nodes")
    down = _integer(row["down"], f"{label} down")
    seed = _integer(row["seed"], f"{label} seed")
    seconds = _number(row["seconds"], f"{label} seconds")
    loss = _number(row["loss"], f"{label} loss")
    if nodes < 2 or not (0 <= down <= nodes - 2) or seconds <= 0 or not (0 <= loss <= 1):
        raise ValueError(f"{label}: invalid nodes, down, seconds or loss")
    if algorithm not in config["algorithms"]:
        check.issues.append(f"{label}: algorithm {algorithm!r} missing from config.json")
    for name, actual in (("groups", groups), ("nodes", nodes), ("down", down),
                         ("seconds", seconds), ("loss", loss)):
        check.compare(f"{label} config {name}", actual, config[name])

    actual_ids = set(reports)
    expected_ids = set(range(nodes))
    if actual_ids != expected_ids:
        check.issues.append(
            f"{label}: missing nodes {sorted(expected_ids - actual_ids)}, "
            f"unexpected nodes {sorted(actual_ids - expected_ids)}"
        )
    source = reports.get(0)
    if source and source["down"]:
        check.issues.append(f"{label}: source is down")
    if source:
        check.compare(f"{label} source first_ms", source["first_ms"], None)
    down_ids = sorted(node_id for node_id, report in reports.items() if report["down"])
    check.compare(f"{label} down count", len(down_ids), down)
    expected_down = failure_sets.setdefault((nodes, down, seed), down_ids)
    check.compare(f"{label} down node IDs for seed {seed}", down_ids, expected_down)

    times_ms = []
    missing_receivers = []
    for node_id, report in sorted(reports.items()):
        receiver = f"{label} node {node_id}"
        if report["queries"] > report["sent"]:
            check.issues.append(f"{receiver}: queries exceed sent datagrams")
        data_count = report["sent"] - report["queries"]
        wire_payload_bytes = 128 * data_count + 9 * report["queries"]
        check.compare(f"{receiver} bytes_sent", report["bytes_sent"], wire_payload_bytes)
        if report["down"]:
            check.compare(f"{receiver} first_ms while down", report["first_ms"], None)
            for name in COUNTERS:
                check.compare(f"{receiver} {name} while down", report[name], 0)
        if not 0 < node_id < nodes or report["down"]:
            continue
        first_ms = report["first_ms"]
        if first_ms is None:
            missing_receivers.append(node_id)
        elif 0 <= first_ms < seconds * 1000:
            times_ms.append(first_ms)
        else:
            check.issues.append(f"{receiver}: first_ms {first_ms} outside the trial window")
    times_ms.sort()

    available = nodes - 1 - down
    metrics = {
        "available": available,
        "delivered": len(times_ms),
        "coverage_pct": 100 * len(times_ms) / available,
        **_threshold_times(times_ms, available),
        "source_sent": source["sent"] if source else 0,
        **{name: sum(report[name] for report in reports.values()) for name in COUNTERS},
    }
    for name, expected in metrics.items():
        metric_label = f"{label} {name}"
        if name in TIMES and row[name] == "":
            actual = None
        elif name in TIMES or name == "coverage_pct":
            actual = _number(row[name], metric_label)
        else:
            actual = _integer(row[name], metric_label)
        check.compare(metric_label, actual, expected)
    if loss == 1:
        check.compare(f"{label} delivered at loss=1", len(times_ms), 0)
    if loss == 0:
        check.compare(f"{label} artificial drops at loss=0", metrics["dropped"], 0)

    if groups == "native" and loss == 0 and down == 0 and algorithm in ALGORITHMS[:3]:
        group_size = config["group_size"]
        expected_sent = {
            "singlecast": nodes - 1,
            "multicast": (nodes - 2 + group_size) // group_size,
            "broadcast": 1,
        }
        check.compare(f"{label} native {algorithm} source_sent", metrics["source_sent"],
                      expected_sent[algorithm])
        if missing_receivers and config.get("delay_ms", 0) == 0:
            diagnostic = (
                f"{label} native {algorithm}: {len(times_ms)}/{available} deliveries, "
                f"missing receiver IDs {_format_ids(missing_receivers)}"
            )
            if algorithm == "multicast":
                affected_groups = sorted({(node_id - 1) // group_size + 1 for node_id in missing_receivers})
                diagnostic += f", affected multicast groups {_format_ids(affected_groups)}"
            if require_native_delivery:
                check.issues.append(diagnostic)
            else:
                check.notices.append(diagnostic)
    if "address_books" in config and "address_book" in row:
        index = _integer(row["address_book"], f"{label} address_book")
        if not 0 <= index < len(config["address_books"]):
            check.issues.append(f"{label}: unknown address book {index}")
    return RecomputedTrial(algorithm, seed, seconds, times_ms, metrics)


def _check_address_books(config, check):
    if "address_books" not in config:
        return
    books = config["address_books"]
    if not isinstance(books, list):
        raise ValueError("config.json: expected a list of address books")
    check.compare("config.json participants", config.get("participants"), books[0] if books else [])
    for index, book in enumerate(books):
        label = f"config.json address book {index}"
        if not isinstance(book, list):
            raise ValueError(f"{label}: expected a list of addresses")
        check.compare(f"{label} node count", len(book), config["nodes"])
        addresses = []
        for node_id, entry in enumerate(book):
            if not isinstance(entry, dict) or not {"ip", "udp_port", "node_id"} <= entry.keys():
                raise ValueError(f"{label}: invalid node address {entry!r}")
            check.compare(f"{label} assigned node ID", entry["node_id"], node_id)
            port = _integer(entry["udp_port"], f"{label} UDP port")
            if not 1 <= port <= 65535:
                check.issues.append(f"{label}: UDP port {port} is outside 1..65535")
            addresses.append((IPv4Address(entry["ip"]), port))
        if addresses != sorted(set(addresses)):
            check.issues.append(f"{label}: addresses are duplicated or out of order")


def _check_plan(config, trials, failure_sets, check):
    if "plan" not in config:
        return
    plan = config["plan"]
    down_by_seed = {}
    planned = set()
    if not isinstance(plan, list):
        raise ValueError("config.json: expected a list of repetitions in plan")
    for entry in plan:
        if not isinstance(entry, dict) or not {"seed", "algorithms", "down_ids"} <= entry.keys():
            raise ValueError(f"config.json: invalid repetition {entry!r}")
        seed = _integer(entry["seed"], "config.json plan seed")
        if seed in down_by_seed:
            check.issues.append(f"config.json: duplicate seed {seed} in plan")
        down_ids = entry["down_ids"]
        if (not isinstance(down_ids, list) or len(down_ids) != config["down"]
                or any(type(node_id) is not int or not 1 <= node_id < config["nodes"]
                       for node_id in down_ids) or len(set(down_ids)) != len(down_ids)):
            raise ValueError(f"config.json seed {seed}: invalid down_ids {down_ids!r}")
        down_by_seed[seed] = sorted(down_ids)
        algorithms = entry["algorithms"]
        if (not isinstance(algorithms, list) or any(name not in ALGORITHMS for name in algorithms)
                or sorted(algorithms) != sorted(config["algorithms"])):
            raise ValueError(f"config.json seed {seed}: invalid algorithms in plan")
        planned.update((seed, algorithm) for algorithm in algorithms)
    for (_, _, seed), down_ids in failure_sets.items():
        check.compare(f"config.json planned down IDs for seed {seed}", down_ids, down_by_seed.get(seed))
    completed = set()
    for trial_id, trial in trials.items():
        key = (trial.seed, trial.algorithm)
        if key not in planned or key in completed:
            check.issues.append(f"trial {trial_id}: unexpected or repeated planned run {key!r}")
        completed.add(key)
    if config.get("status") == "completed" and completed != planned:
        check.issues.append(f"config.json: completed series is missing planned runs {sorted(planned - completed)}")


def _check_logs(directory, config, trials, check):
    for name, file_name, is_diagnostic in (
        ("technical_errors", "errors.jsonl", False),
        ("diagnostics", "diagnostics.jsonl", True),
    ):
        if name not in config:
            continue
        records = list(_read_jsonl(directory / file_name))
        check.compare(f"config.json {name}", config[name], len(records))
        for label, record in records:
            if "trial_id" not in record and not is_diagnostic:
                continue
            trial_id = _trial_id(record.get("trial_id"), label)
            if (trial_id in trials) != is_diagnostic:
                check.issues.append(f"{label}: trial {trial_id} has inconsistent completion status")


def _check_curves(path, trials, check):
    last_points = {}
    for row in _read_csv(path, CURVE_FIELDS):
        check.curve_points += 1
        trial_id = _trial_id(row["trial_id"], path.name)
        label = f"curves.csv trial {trial_id}"
        trial = trials.get(trial_id)
        if trial is None:
            check.issues.append(f"{label}: no matching run")
            continue
        check.compare(f"{label} algorithm", row["algorithm"], trial.algorithm)
        time_ms = _number(row["time_ms"], f"{label} time_ms")
        previous = last_points.get(trial_id)
        if previous is None:
            check.compare(f"{label} first point", time_ms, 0.0)
        elif time_ms <= previous:
            check.issues.append(f"{label}: time_ms must increase ({previous} then {time_ms})")
        if not 0 <= time_ms <= trial.seconds * 1000 + 1e-6:
            check.issues.append(f"{label}: time_ms {time_ms} outside the trial window")
        last_points[trial_id] = time_ms
        delivered = bisect_right(trial.times_ms, time_ms)
        expected = 100 * delivered / trial.metrics["available"]
        actual = _number(row["coverage_pct"], f"{label} coverage_pct")
        check.compare(f"{label} coverage_pct at {time_ms:g} ms", actual, expected)
    for trial_id, trial in trials.items():
        check.compare(f"curves.csv trial {trial_id} last point",
                      last_points.get(trial_id), trial.seconds * 1000)


def _check_summary(path, trials, config, check):
    grouped = {algorithm: [] for algorithm in config["algorithms"]}
    for trial in trials.values():
        if trial.algorithm in grouped:
            grouped[trial.algorithm].append(trial.metrics)

    seen = set()
    for row in _read_csv(path, SUMMARY_FIELDS):
        algorithm = row["algorithm"]
        label = f"summary.csv {algorithm}"
        if algorithm not in grouped or algorithm in seen:
            check.issues.append(f"{label}: unexpected or duplicate algorithm")
            continue
        seen.add(algorithm)
        runs = grouped[algorithm]
        times = {name: [run[name] for run in runs if run[name] is not None] for name in TIMES}
        t95_reached = len(times["t95_ms"])
        expected = {
            "groups": config["groups"],
            "nodes": config["nodes"],
            "loss": config["loss"],
            "down": config["down"],
            "available": config["nodes"] - 1 - config["down"],
            "valid_runs": len(runs),
            "t95_reached": t95_reached,
            "t95_success_rate": t95_reached / len(runs) if runs else None,
            "t100_reached": len(times["t100_ms"]),
            **{f"median_{name}": median(values) if values else None for name, values in times.items()},
            **{f"mean_{name}": sum(run[name] for run in runs) / len(runs) if runs else None
               for name in SUMMARY_MEANS},
        }
        for name, value in expected.items():
            metric_label = f"{label} {name}"
            if name == "groups":
                actual = row[name]
            elif name in ("nodes", "down", "available", "valid_runs", "t95_reached", "t100_reached"):
                actual = _integer(row[name], metric_label)
            else:
                actual = _number(row[name], metric_label) if row[name] != "" else None
            check.compare(metric_label, actual, value)
    if missing := grouped.keys() - seen:
        check.issues.append(f"summary.csv: missing algorithms {sorted(missing)}")


def validate_series(directory, *, require_native_delivery=False):
    """Return all metric discrepancies found in the artifacts of one series."""
    directory = Path(directory)
    check = Validation()
    try:
        with (directory / "config.json").open(encoding="utf-8-sig") as stream:
            config = json.load(stream)
        if not isinstance(config, dict):
            raise ValueError("config.json: expected a JSON object")
        config.update(_series_parameters(config))
        _check_address_books(config, check)
        reports = _reports_by_trial(directory / "nodes.jsonl", check)
        check.node_reports = sum(len(group) for group in reports.values())
        trials = {}
        failure_sets = {}
        for row in _read_csv(directory / "runs.csv", RUN_FIELDS):
            trial_id = _trial_id(row["trial_id"], "runs.csv")
            if trial_id in trials:
                check.issues.append(f"runs.csv: duplicate trial_id {trial_id}")
                continue
            trial = _recompute_trial(row, reports.get(trial_id, {}), config, failure_sets,
                                     check, require_native_delivery)
            trials[trial_id] = trial
        check.trials = len(trials)
        if not trials:
            check.issues.append("runs.csv: no completed trials")
        if "valid_runs" in config:
            check.compare("config.json valid_runs", config["valid_runs"], check.trials)
        for trial_id in sorted(reports.keys() - trials.keys()):
            check.issues.append(f"nodes.jsonl: trial {trial_id} has no matching run")
        _check_plan(config, trials, failure_sets, check)
        _check_logs(directory, config, trials, check)
        _check_curves(directory / "curves.csv", trials, check)
        _check_summary(directory / "summary.csv", trials, config, check)
    except (OSError, ValueError, csv.Error) as error:
        check.issues.append(str(error))
    return check


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path, help="directory of a single series")
    parser.add_argument("--require-native-delivery", action="store_true",
                        help="fail if a fault-free native one-shot trial missed a receiver")
    args = parser.parse_args(argv)
    result = validate_series(args.directory, require_native_delivery=args.require_native_delivery)
    print(f"{args.directory}: {result.trials} trials, {result.node_reports} node reports, "
          f"{result.curve_points} curve points")
    for notice in result.notices:
        print(f"NOTICE {notice}", file=sys.stderr)
    for issue in result.issues:
        print(f"ERROR {issue}", file=sys.stderr)
    return int(bool(result.issues))


if __name__ == "__main__":
    raise SystemExit(main())

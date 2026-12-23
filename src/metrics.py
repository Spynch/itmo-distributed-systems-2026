"""Per-node counters, delivery thresholds, series aggregates and Prometheus text."""

import statistics
from dataclasses import dataclass, fields
from typing import Iterable

from .config import RunConfig
from .transport import DATA_SIZE, QUERY_SIZE


@dataclass(slots=True)
class Counters:
    sent: int = 0
    queries: int = 0
    bytes_sent: int = 0
    duplicates: int = 0
    dropped: int = 0
    socket_errors: int = 0


COUNTERS = tuple(field.name for field in fields(Counters))
PERCENTILES = (50, 95, 99, 100)
TIMES = tuple(f"t{percentile}_ms" for percentile in PERCENTILES)
RUN_FIELDS = (
    "trial_id", "algorithm", "groups", "nodes", "loss", "down", "seed", "seconds", "available", "delivered",
    "coverage_pct", *TIMES, "source_sent", *COUNTERS, "attempt", "address_book",
)
SUMMARY_FIELDS = (
    "algorithm", "groups", "nodes", "loss", "down", "available", "valid_runs", "t95_reached", "t95_success_rate",
    "t100_reached", "mean_delivered", "mean_coverage_pct", *(f"median_{key}" for key in TIMES),
    "mean_source_sent", *(f"mean_{key}" for key in COUNTERS),
)


def validate_report(message: dict, trial_id: int, node_id: int, down: bool, seconds: float) -> dict:
    if message.get("down") is not down:
        raise ValueError("unexpected down flag")
    if "first_ms" not in message:
        raise ValueError("missing first_ms")
    first_ms = message["first_ms"]
    if first_ms is not None:
        if down or node_id == 0:
            raise ValueError("delivery reported by the source or a disabled node")
        if type(first_ms) not in (int, float) or not 0 <= first_ms < seconds * 1000:
            raise ValueError("first_ms is outside the measurement window")
    counters = {name: message.get(name) for name in COUNTERS}
    if any(type(value) is not int or value < 0 for value in counters.values()):
        raise ValueError("missing or invalid UDP counters")
    if down and any(counters.values()):
        raise ValueError("disabled node reported UDP activity")
    sent, queries = counters["sent"], counters["queries"]
    if queries > sent or counters["bytes_sent"] != queries * QUERY_SIZE + (sent - queries) * DATA_SIZE:
        raise ValueError("UDP send, query and byte counters disagree")
    return {"trial_id": trial_id, "node_id": node_id, "down": down, "first_ms": first_ms, **counters}


def delivery_times(reports: Iterable[dict], seconds: float) -> list[float]:
    return sorted(
        report["first_ms"] for report in reports
        if report["node_id"] != 0 and not report["down"]
        and report["first_ms"] is not None and 0 <= report["first_ms"] < seconds * 1000
    )


def delivery_thresholds(times: list[float], available: int) -> dict[str, float | None]:
    ranks = [(percentile * available + 99) // 100 for percentile in PERCENTILES]
    return {
        key: times[rank - 1] if 0 < rank <= len(times) else None
        for key, rank in zip(TIMES, ranks)
    }


def summarize_trial(
    config: RunConfig,
    algorithm: str,
    seed: int,
    trial_id: int,
    attempt: int,
    address_book: int,
    reports: list[dict],
) -> dict:
    available = config.nodes - 1 - config.down
    times = delivery_times(reports, config.seconds)
    return {
        "trial_id": trial_id, "algorithm": algorithm, "groups": config.groups,
        "nodes": config.nodes, "loss": config.loss, "down": config.down, "seed": seed, "seconds": config.seconds,
        "available": available, "delivered": len(times), "coverage_pct": 100 * len(times) / available,
        **delivery_thresholds(times, available),
        "source_sent": reports[0]["sent"],
        **{key: sum(report[key] for report in reports) for key in COUNTERS},
        "attempt": attempt, "address_book": address_book,
    }


def summarize_series(config: RunConfig, runs: list[dict]) -> Iterable[dict]:
    for algorithm in config.algorithms:
        selected = [run for run in runs if run["algorithm"] == algorithm]
        timing = {key: [run[key] for run in selected if run[key] is not None] for key in TIMES}
        aggregates = {
            f"mean_{key}": statistics.fmean(run[key] for run in selected) if selected else None
            for key in ("delivered", "coverage_pct", "source_sent", *COUNTERS)
        }
        yield {
            "algorithm": algorithm, "groups": config.groups, "nodes": config.nodes, "loss": config.loss,
            "down": config.down, "available": config.nodes - 1 - config.down, "valid_runs": len(selected),
            "t95_reached": len(timing["t95_ms"]),
            "t95_success_rate": len(timing["t95_ms"]) / len(selected) if selected else None,
            "t100_reached": len(timing["t100_ms"]),
            **{f"median_{key}": statistics.median(values) if values else None for key, values in timing.items()},
            **aggregates,
        }


PROMETHEUS_FIELDS = {
    "coverage_pct": "Percentage of available recipients reached in the last valid trial.",
    "t95_seconds": "Time to reach 95 percent of available recipients in the last valid trial, in seconds.",
    "sent": "UDP send calls by all nodes in the last valid trial.",
    "source_sent": "UDP send calls by the source in the last valid trial.",
    "bytes_sent": "Application UDP payload bytes submitted for sending in the last valid trial.",
    "dropped": "Incoming UDP copies discarded by the loss model in the last valid trial.",
    "socket_errors": "UDP socket errors observed in the last valid trial.",
}


def prometheus_text(registered: int, active: bool, latest: dict[str, dict]) -> str:
    lines = [
        "# HELP lab_registered_nodes Number of currently registered nodes.",
        "# TYPE lab_registered_nodes gauge",
        f"lab_registered_nodes {registered}",
        "# HELP lab_series_active Whether a series is running.",
        "# TYPE lab_series_active gauge",
        f"lab_series_active {int(active)}",
    ]
    for field, help_text in PROMETHEUS_FIELDS.items():
        name = f"lab_{field}"
        lines.extend((f"# HELP {name} {help_text}", f"# TYPE {name} gauge"))
        for algorithm, run in sorted(latest.items()):
            if field == "t95_seconds":
                value = run["t95_ms"] / 1000 if run["t95_ms"] is not None else "NaN"
            else:
                value = run[field]
            lines.append(f'{name}{{algorithm="{algorithm}"}} {value}')
    return "\n".join(lines) + "\n"

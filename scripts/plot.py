#!/usr/bin/env python3
"""Analysis and SVG plotting tool for UDP Lab experiment results.

Usage:
    py scripts/plot.py results
    py scripts/plot.py results --out results/plots --step-ms 25
    py scripts/plot.py --manifest results/_matrix_manifests/matrix_....json
    py scripts/plot.py results --series series-2026... series-2026...
    py scripts/plot.py results --interval-ms 100 --seconds 3

Strictly separates cohorts by mode (`native` vs `emulated`) and experiment
parameters (`nodes`, `seconds`, `fanout`, `interval_ms`, `group_size`,
`delay_ms`) so incompatible series (different intervals, window lengths,
modes, or topologies) are never merged.

Reconstructs coverage-over-time curves directly from `nodes.jsonl` first
delivery timestamps (falling back to `curves.csv` if `nodes.jsonl` is absent).

Generates pure-SVG charts using only the Python standard library:
  1. Coverage over time per scenario + overview grid
  2. Median T95 (among achieved) & T95 success rate vs packet loss (down=0)
  3. Coverage vs packet loss (down=0)
  4. Median T95 (among achieved) & T95 success rate vs down nodes (loss=0)
  5. Coverage vs down nodes (loss=0)
  6. Combined faults / multi-scenario comparison (coverage, T95 success, T95)
  7. Speed (median T95) vs cost (mean sends, log scale)
  8. Per-cohort CSV summary tables and an HTML gallery (`index.html`)
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

ALGO_ORDER = [
    "singlecast",
    "multicast",
    "broadcast",
    "push",
    "pull",
    "push_pull",
    "broadcast_pull",
]

ALGO_STYLE: dict[str, tuple[str, str]] = {
    "singlecast": ("#1f77b4", "circle"),
    "multicast": ("#ff7f0e", "square"),
    "broadcast": ("#2ca02c", "triangle"),
    "push": ("#d62728", "diamond"),
    "pull": ("#9467bd", "inv_triangle"),
    "push_pull": ("#8c564b", "cross"),
    "broadcast_pull": ("#e377c2", "hex"),
}

FALLBACK_COLORS = [
    "#17becf",
    "#bcbd22",
    "#7f7f7f",
    "#393b79",
    "#637939",
    "#8c6d31",
    "#843c39",
]
FALLBACK_SHAPES = ["circle", "square", "triangle", "diamond", "inv_triangle", "cross", "hex"]

FONT_FAMILY = "Segoe UI, Inter, -apple-system, BlinkMacSystemFont, Arial, sans-serif"


@dataclass(frozen=True)
class CohortKey:
    mode: str
    nodes: int
    seconds: float
    fanout: int | None
    interval_ms: float | None
    group_size: int | None
    delay_ms: float | None
    arp_mode: str = ""

    def slug(self) -> str:
        parts = [
            _sanitize_slug(self.mode),
            f"n{self.nodes}",
            f"w{_fmt_slug_num(self.seconds)}s",
        ]
        if self.fanout is not None:
            parts.append(f"k{self.fanout}")
        if self.interval_ms is not None:
            parts.append(f"i{_fmt_slug_num(self.interval_ms)}ms")
        if self.group_size is not None:
            parts.append(f"g{self.group_size}")
        if self.delay_ms is not None:
            parts.append(f"d{_fmt_slug_num(self.delay_ms)}ms")
        if self.arp_mode:
            parts.append("arp_" + _sanitize_slug(self.arp_mode))
        return "_".join(parts)

    def label(self) -> str:
        parts = [
            f"mode={self.mode}",
            f"N={self.nodes}",
            f"W={_fmt_num(self.seconds)}s",
        ]
        if self.fanout is not None:
            parts.append(f"k={self.fanout}")
        if self.interval_ms is not None:
            parts.append(f"interval={_fmt_num(self.interval_ms)}ms")
        if self.group_size is not None:
            parts.append(f"group={self.group_size}")
        if self.delay_ms is not None:
            parts.append(f"delay={_fmt_num(self.delay_ms)}ms")
        return ", ".join(parts)


@dataclass
class TrialRecord:
    series_dir: Path
    trial_id: str
    algorithm: str
    cohort: CohortKey
    loss: float
    down: int
    seed: int | None
    available: int
    delivered: int
    coverage_pct: float
    t50_ms: float | None
    t95_ms: float | None
    t99_ms: float | None
    t100_ms: float | None
    source_sent: float
    sent: float
    queries: float
    bytes_sent: float
    duplicates: float
    dropped: float
    socket_errors: float
    first_deliveries_ms: list[float] | None = None
    fallback_curve: list[tuple[float, float]] | None = None


@dataclass
class AggStats:
    cohort: CohortKey
    loss: float
    down: int
    algorithm: str
    trials: int
    available: int
    delivered_mean: float
    coverage_median: float
    coverage_mean: float
    coverage_p25: float
    coverage_p75: float
    t50_median: float | None
    t95_median: float | None
    t95_p25: float | None
    t95_p75: float | None
    t95_success_count: int
    t95_success_rate_pct: float
    t99_median: float | None
    t100_median: float | None
    t100_success_rate_pct: float
    source_sent_mean: float
    sent_mean: float
    sent_median: float
    queries_mean: float
    bytes_sent_mean: float
    duplicates_mean: float
    dropped_mean: float
    socket_errors_sum: float


def _sanitize_slug(raw: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in raw.strip().lower())
    return cleaned or "unknown"


def _fmt_num(val: float | int) -> str:
    if isinstance(val, int):
        return str(val)
    if float(val).is_integer():
        return str(int(val))
    return f"{val:g}"


def _fmt_slug_num(val: float | int) -> str:
    return _fmt_num(val).replace(".", "p")


def _parse_optional_float(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        v = float(raw)
        return v if math.isfinite(v) else None
    text = str(raw).strip()
    if not text or text.lower() in ("none", "null", "nan", "inf", "-inf", "n/a", "-"):
        return None
    try:
        v = float(text)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _parse_optional_int(raw: Any) -> int | None:
    v = _parse_optional_float(raw)
    if v is None:
        return None
    return int(round(v))


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute quantile of empty sequence")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _algo_sort_key(algo: str) -> tuple[int, str]:
    try:
        return (ALGO_ORDER.index(algo), algo)
    except ValueError:
        return (len(ALGO_ORDER), algo)


def _algo_style(algo: str) -> tuple[str, str]:
    if algo in ALGO_STYLE:
        return ALGO_STYLE[algo]
    idx = abs(hash(algo)) % len(FALLBACK_COLORS)
    return FALLBACK_COLORS[idx], FALLBACK_SHAPES[idx % len(FALLBACK_SHAPES)]


def _scenario_label(loss: float, down: int) -> str:
    if loss == 0 and down == 0:
        return "База (loss=0%, down=0)"
    parts = []
    if loss > 0:
        parts.append(f"loss={_fmt_num(round(loss * 100, 4))}%")
    if down > 0:
        parts.append(f"down={down}")
    return ", ".join(parts)


def _scenario_slug(loss: float, down: int) -> str:
    if loss == 0 and down == 0:
        return "baseline"
    loss_pct = round(loss * 100, 4)
    return f"loss{_fmt_slug_num(loss_pct)}_down{down}"


def _scenario_category(loss: float, down: int) -> str:
    if loss == 0 and down == 0:
        return "baseline"
    if loss > 0 and down == 0:
        return "loss"
    if loss == 0 and down > 0:
        return "down"
    return "combined"


def discover_series_dirs(results_dir: Path) -> list[Path]:
    if not results_dir.exists():
        return []
    found: list[Path] = []
    if (results_dir / "runs.csv").is_file():
        found.append(results_dir)
    for runs_csv in sorted(results_dir.rglob("runs.csv")):
        parent = runs_csv.parent
        rel_parts = parent.relative_to(results_dir).parts
        if any(part.startswith("_") or part == "plots" for part in rel_parts):
            continue
        if parent not in found:
            found.append(parent)
    return found


def discover_series_from_manifest(
    manifest_path: Path,
    results_dir: Path | None = None,
) -> list[Path]:
    with manifest_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or not isinstance(data.get("executions"), list):
        raise ValueError(f"Invalid matrix manifest JSON: {manifest_path}")

    candidate_bases: list[Path] = []
    if results_dir is not None:
        candidate_bases.append(results_dir)
    # Manifests normally live under <results_dir>/_matrix_manifests/<file>.json
    if manifest_path.parent.name == "_matrix_manifests":
        candidate_bases.append(manifest_path.parent.parent)
    candidate_bases.append(manifest_path.parent)

    resolved: list[Path] = []
    seen: set[Path] = set()
    missing: list[str] = []

    for exe in data["executions"]:
        if not isinstance(exe, dict) or exe.get("status") != "ok":
            continue
        dir_names = exe.get("result_dir_names") or []
        dir_paths = exe.get("result_dirs") or []

        found_for_exe: list[Path] = []
        for raw_p in dir_paths:
            p = Path(raw_p)
            if p.is_dir() and (p / "runs.csv").is_file():
                found_for_exe.append(p)
        if not found_for_exe:
            for name in dir_names:
                for base in candidate_bases:
                    cand = base / name
                    if cand.is_dir() and (cand / "runs.csv").is_file():
                        found_for_exe.append(cand)
                        break

        if not found_for_exe and (dir_names or dir_paths):
            missing.extend(str(x) for x in (dir_paths or dir_names))
        for p in found_for_exe:
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                resolved.append(p)

    if missing:
        print(
            f"Warning: {len(missing)} manifest result dir(s) missing or lack runs.csv: "
            + ", ".join(missing[:5]),
            file=sys.stderr,
        )
    return resolved


def resolve_explicit_series(series_args: list[Path], results_dir: Path) -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()
    for raw in series_args:
        cand = raw
        if not cand.exists() and not cand.is_absolute():
            alt = results_dir / cand
            if alt.exists():
                cand = alt
        if not cand.exists():
            raise FileNotFoundError(f"Selected series path not found: {raw}")
        for sdir in discover_series_dirs(cand):
            rp = sdir.resolve()
            if rp not in seen:
                seen.add(rp)
                resolved.append(sdir)
    return resolved


def _extract_config_params(series_dir: Path) -> dict[str, Any]:
    cfg_path = series_dir / "config.json"
    if not cfg_path.is_file():
        return {}
    try:
        with cfg_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    merged: dict[str, Any] = {}
    for subkey in ("params", "config", "args", "options"):
        sub = raw.get(subkey)
        if isinstance(sub, dict):
            merged.update(sub)
    merged.update(raw)
    return merged


def _load_nodes_jsonl(
    series_dir: Path,
    source_id: int = 0,
) -> dict[str, tuple[int, list[float]]]:
    """Load eligible receiver first-delivery timestamps per trial_id from nodes.jsonl."""
    path = series_dir / "nodes.jsonl"
    if not path.is_file():
        return {}
    per_trial_times: dict[str, list[float]] = defaultdict(list)
    per_trial_avail: dict[str, int] = defaultdict(int)
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                trial_id = str(rec.get("trial_id", "")).strip()
                if not trial_id:
                    continue
                node_id = _parse_optional_int(rec.get("node_id"))
                if node_id is None or node_id == source_id:
                    continue
                if bool(rec.get("down", False)):
                    continue
                per_trial_avail[trial_id] += 1
                first_ms = _parse_optional_float(rec.get("first_ms"))
                if first_ms is not None and first_ms >= 0:
                    per_trial_times[trial_id].append(first_ms)
    except OSError:
        return {}

    result: dict[str, tuple[int, list[float]]] = {}
    for trial_id, avail in per_trial_avail.items():
        times = sorted(per_trial_times.get(trial_id, []))
        result[trial_id] = (avail, times)
    return result


def _load_fallback_curves(series_dir: Path) -> dict[str, list[tuple[float, float]]]:
    path = series_dir / "curves.csv"
    if not path.is_file():
        return {}
    curves: dict[str, list[tuple[float, float]]] = defaultdict(list)
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                trial_id = str(row.get("trial_id", "")).strip()
                t_ms = _parse_optional_float(row.get("time_ms"))
                cov = _parse_optional_float(row.get("coverage_pct"))
                if trial_id and t_ms is not None and cov is not None:
                    curves[trial_id].append((t_ms, cov))
    except OSError:
        return {}
    for tid in curves:
        curves[tid].sort(key=lambda item: item[0])
    return curves


def load_trials(
    results_dir: Path,
    mode_filter: str = "all",
    *,
    series_dirs: list[Path] | None = None,
    interval_ms_filter: float | None = None,
    seconds_filter: float | None = None,
) -> list[TrialRecord]:
    target_dirs = list(series_dirs) if series_dirs is not None else discover_series_dirs(results_dir)
    trials: list[TrialRecord] = []
    seen_keys: set[tuple[Path, str]] = set()

    for sdir in target_dirs:
        cfg = _extract_config_params(sdir)
        source_id = _parse_optional_int(cfg.get("source_id"))
        if source_id is None:
            source_id = 0

        nodes_data = _load_nodes_jsonl(sdir, source_id=source_id)
        fallback_curves = _load_fallback_curves(sdir) if not nodes_data else {}

        cfg_mode = str(cfg.get("groups") or cfg.get("mode") or "").strip().lower()
        cfg_fanout = _parse_optional_int(cfg.get("fanout"))
        cfg_interval = _parse_optional_float(cfg.get("interval_ms") if "interval_ms" in cfg else cfg.get("interval"))
        cfg_group_size = _parse_optional_int(cfg.get("group_size"))
        cfg_delay = _parse_optional_float(cfg.get("delay_ms"))

        runs_path = sdir / "runs.csv"
        with runs_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                trial_id = str(row.get("trial_id", "")).strip()
                algo = str(row.get("algorithm", "")).strip()
                if not trial_id or not algo:
                    continue
                dedup_key = (sdir.resolve(), trial_id)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                raw_mode = str(row.get("groups") or row.get("mode") or cfg_mode or "unknown").strip().lower()
                if mode_filter != "all" and raw_mode != mode_filter:
                    continue

                nodes = _parse_optional_int(row.get("nodes"))
                if nodes is None:
                    nodes = _parse_optional_int(cfg.get("nodes"))
                seconds = _parse_optional_float(row.get("seconds"))
                if seconds is None:
                    seconds = _parse_optional_float(cfg.get("seconds"))
                loss = _parse_optional_float(row.get("loss"))
                down = _parse_optional_int(row.get("down"))
                available = _parse_optional_int(row.get("available"))
                delivered = _parse_optional_int(row.get("delivered"))
                coverage_pct = _parse_optional_float(row.get("coverage_pct"))

                if (
                    nodes is None
                    or seconds is None
                    or loss is None
                    or down is None
                    or available is None
                    or available <= 0
                ):
                    continue

                if delivered is None:
                    delivered = 0
                if coverage_pct is None:
                    coverage_pct = 100.0 * delivered / available

                fanout = _parse_optional_int(row.get("fanout"))
                if fanout is None:
                    fanout = cfg_fanout
                interval_ms = _parse_optional_float(row.get("interval_ms"))
                if interval_ms is None:
                    interval_ms = cfg_interval
                group_size = _parse_optional_int(row.get("group_size"))
                if group_size is None:
                    group_size = cfg_group_size
                delay_ms = _parse_optional_float(row.get("delay_ms"))
                if delay_ms is None:
                    delay_ms = cfg_delay

                # Older pilot runs do not say whether static neighbours were
                # installed manually. Keep each such native series separate.
                arp_mode = ""
                if raw_mode == "native":
                    flag = cfg.get("static_arp")
                    if isinstance(flag, bool):
                        arp_mode = "static" if flag else "dynamic"
                    else:
                        arp_mode = "unknown_" + sdir.name

                cohort = CohortKey(
                    mode=raw_mode,
                    nodes=nodes,
                    seconds=round(seconds, 6),
                    fanout=fanout,
                    interval_ms=round(interval_ms, 6) if interval_ms is not None else None,
                    group_size=group_size,
                    delay_ms=round(delay_ms, 6) if delay_ms is not None else None,
                    arp_mode=arp_mode,
                )

                if seconds_filter is not None and not math.isclose(cohort.seconds, seconds_filter, rel_tol=1e-6, abs_tol=1e-6):
                    continue
                if interval_ms_filter is not None:
                    if cohort.interval_ms is None or not math.isclose(cohort.interval_ms, interval_ms_filter, rel_tol=1e-6, abs_tol=1e-6):
                        continue

                first_ms_list: list[float] | None = None
                fb_curve: list[tuple[float, float]] | None = None
                if trial_id in nodes_data:
                    _, raw_times = nodes_data[trial_id]
                    window_ms = seconds * 1000.0
                    first_ms_list = [t for t in raw_times if 0.0 <= t < window_ms]
                elif trial_id in fallback_curves:
                    fb_curve = fallback_curves[trial_id]
                elif not fallback_curves:
                    # Lazy-load curves.csv if nodes.jsonl existed but missed this trial_id
                    fallback_curves = _load_fallback_curves(sdir)
                    if trial_id in fallback_curves:
                        fb_curve = fallback_curves[trial_id]

                trials.append(
                    TrialRecord(
                        series_dir=sdir,
                        trial_id=trial_id,
                        algorithm=algo,
                        cohort=cohort,
                        loss=round(loss, 6),
                        down=down,
                        seed=_parse_optional_int(row.get("seed")),
                        available=available,
                        delivered=delivered,
                        coverage_pct=coverage_pct,
                        t50_ms=_parse_optional_float(row.get("t50_ms")),
                        t95_ms=_parse_optional_float(row.get("t95_ms")),
                        t99_ms=_parse_optional_float(row.get("t99_ms")),
                        t100_ms=_parse_optional_float(row.get("t100_ms")),
                        source_sent=_parse_optional_float(row.get("source_sent")) or 0.0,
                        sent=_parse_optional_float(row.get("sent")) or 0.0,
                        queries=_parse_optional_float(row.get("queries")) or 0.0,
                        bytes_sent=_parse_optional_float(row.get("bytes_sent")) or 0.0,
                        duplicates=_parse_optional_float(row.get("duplicates")) or 0.0,
                        dropped=_parse_optional_float(row.get("dropped")) or 0.0,
                        socket_errors=_parse_optional_float(row.get("socket_errors")) or 0.0,
                        first_deliveries_ms=first_ms_list,
                        fallback_curve=fb_curve,
                    )
                )

    return trials


def aggregate_cohort(cohort: CohortKey, trials: list[TrialRecord]) -> list[AggStats]:
    grouped: dict[tuple[float, int, str], list[TrialRecord]] = defaultdict(list)
    for tr in trials:
        grouped[(tr.loss, tr.down, tr.algorithm)].append(tr)

    rows: list[AggStats] = []
    for (loss, down, algo), items in sorted(
        grouped.items(), key=lambda kv: (kv[0][0], kv[0][1], _algo_sort_key(kv[0][2]))
    ):
        covs = sorted(x.coverage_pct for x in items)
        t50s = sorted(x.t50_ms for x in items if x.t50_ms is not None)
        t95s = sorted(x.t95_ms for x in items if x.t95_ms is not None)
        t99s = sorted(x.t99_ms for x in items if x.t99_ms is not None)
        t100s = sorted(x.t100_ms for x in items if x.t100_ms is not None)
        sents = sorted(x.sent for x in items)

        n = len(items)
        rows.append(
            AggStats(
                cohort=cohort,
                loss=loss,
                down=down,
                algorithm=algo,
                trials=n,
                available=items[0].available,
                delivered_mean=statistics.fmean(x.delivered for x in items),
                coverage_median=_quantile(covs, 0.5),
                coverage_mean=statistics.fmean(covs),
                coverage_p25=_quantile(covs, 0.25),
                coverage_p75=_quantile(covs, 0.75),
                t50_median=_quantile(t50s, 0.5) if t50s else None,
                t95_median=_quantile(t95s, 0.5) if t95s else None,
                t95_p25=_quantile(t95s, 0.25) if t95s else None,
                t95_p75=_quantile(t95s, 0.75) if t95s else None,
                t95_success_count=len(t95s),
                t95_success_rate_pct=100.0 * len(t95s) / n,
                t99_median=_quantile(t99s, 0.5) if t99s else None,
                t100_median=_quantile(t100s, 0.5) if t100s else None,
                t100_success_rate_pct=100.0 * len(t100s) / n,
                source_sent_mean=statistics.fmean(x.source_sent for x in items),
                sent_mean=statistics.fmean(sents),
                sent_median=_quantile(sents, 0.5),
                queries_mean=statistics.fmean(x.queries for x in items),
                bytes_sent_mean=statistics.fmean(x.bytes_sent for x in items),
                duplicates_mean=statistics.fmean(x.duplicates for x in items),
                dropped_mean=statistics.fmean(x.dropped for x in items),
                socket_errors_sum=sum(x.socket_errors for x in items),
            )
        )
    return rows


def reconstruct_trial_curve(trial: TrialRecord, grid_ms: list[float]) -> list[float] | None:
    if trial.first_deliveries_ms is not None:
        times = trial.first_deliveries_ms
        avail = trial.available
        n_times = len(times)
        idx = 0
        out: list[float] = []
        for t in grid_ms:
            while idx < n_times and times[idx] <= t:
                idx += 1
            out.append(100.0 * idx / avail)
        return out

    if trial.fallback_curve:
        pts = trial.fallback_curve
        n_pts = len(pts)
        idx = 0
        last_cov = 0.0
        out = []
        for t in grid_ms:
            while idx < n_pts and pts[idx][0] <= t:
                last_cov = pts[idx][1]
                idx += 1
            out.append(last_cov)
        return out

    return None


def make_time_grid(seconds: float, step_ms: float) -> list[float]:
    total_ms = seconds * 1000.0
    grid: list[float] = []
    i = 0
    while True:
        t = round(i * step_ms, 6)
        if t >= total_ms:
            if not grid or grid[-1] < total_ms:
                grid.append(total_ms)
            break
        grid.append(t)
        i += 1
    return grid


# ---------------------------------------------------------------------------
# Pure-stdlib SVG Rendering Helpers
# ---------------------------------------------------------------------------


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _nice_ticks(vmin: float, vmax: float, count: int = 5) -> list[float]:
    if not math.isfinite(vmin) or not math.isfinite(vmax):
        return [0.0, 1.0]
    if vmax <= vmin:
        vmax = vmin + (1.0 if vmin == 0 else abs(vmin) * 0.2)
    span = vmax - vmin
    raw_step = span / max(count - 1, 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.0:
        step = 1.0 * mag
    elif norm <= 2.0:
        step = 2.0 * mag
    elif norm <= 2.5:
        step = 2.5 * mag
    elif norm <= 5.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    start = math.floor(vmin / step) * step
    ticks: list[float] = []
    v = start
    while v <= vmax + step * 1e-6 and len(ticks) < 30:
        ticks.append(round(v, 9))
        v += step
    if not ticks:
        ticks = [vmin, vmax]
    return ticks


def _svg_marker(shape: str, cx: float, cy: float, r: float, color: str) -> str:
    if shape == "circle":
        return f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{color}" stroke="#ffffff" stroke-width="1"/>'
    if shape == "square":
        return (
            f'<rect x="{cx - r:.2f}" y="{cy - r:.2f}" width="{2 * r:.2f}" height="{2 * r:.2f}" '
            f'fill="{color}" stroke="#ffffff" stroke-width="1"/>'
        )
    if shape == "triangle":
        pts = f"{cx:.2f},{cy - r * 1.15:.2f} {cx - r * 1.05:.2f},{cy + r * 0.95:.2f} {cx + r * 1.05:.2f},{cy + r * 0.95:.2f}"
        return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="1"/>'
    if shape == "inv_triangle":
        pts = f"{cx:.2f},{cy + r * 1.15:.2f} {cx - r * 1.05:.2f},{cy - r * 0.95:.2f} {cx + r * 1.05:.2f},{cy - r * 0.95:.2f}"
        return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="1"/>'
    if shape == "diamond":
        pts = f"{cx:.2f},{cy - r * 1.2:.2f} {cx + r * 1.1:.2f},{cy:.2f} {cx:.2f},{cy + r * 1.2:.2f} {cx - r * 1.1:.2f},{cy:.2f}"
        return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="1"/>'
    if shape == "cross":
        return (
            f'<g stroke="{color}" stroke-width="2.2" stroke-linecap="round">'
            f'<line x1="{cx - r:.2f}" y1="{cy - r:.2f}" x2="{cx + r:.2f}" y2="{cy + r:.2f}"/>'
            f'<line x1="{cx - r:.2f}" y1="{cy + r:.2f}" x2="{cx + r:.2f}" y2="{cy - r:.2f}"/>'
            f"</g>"
        )
    # hex
    pts = " ".join(
        f"{cx + r * 1.15 * math.cos(math.radians(60 * k)):.2f},{cy + r * 1.15 * math.sin(math.radians(60 * k)):.2f}"
        for k in range(6)
    )
    return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="1"/>'


def _svg_wrap(width: int, height: int, body: list[str]) -> str:
    return "\n".join(
        [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
            "<style>",
            f"  text {{ font-family: {FONT_FAMILY}; fill: #1e293b; }}",
            "  .title { font-size: 16px; font-weight: 700; }",
            "  .subtitle { font-size: 11.5px; fill: #475569; }",
            "  .panel-title { font-size: 13px; font-weight: 600; fill: #0f172a; }",
            "  .axis-label { font-size: 12px; font-weight: 600; fill: #334155; }",
            "  .tick { font-size: 10.5px; fill: #475569; }",
            "  .legend { font-size: 11px; fill: #1e293b; }",
            "  .note { font-size: 10.5px; fill: #64748b; }",
            "  .bar-val { font-size: 9.5px; fill: #334155; }",
            "</style>",
            *body,
            "</svg>",
            "",
        ]
    )


def _draw_legend_row(
    algos: list[str],
    x_start: float,
    y: float,
    max_width: float,
    extra_labels: dict[str, str] | None = None,
) -> tuple[list[str], float]:
    out: list[str] = []
    cx = x_start
    cy = y
    row_h = 20.0
    for algo in algos:
        color, shape = _algo_style(algo)
        lbl = extra_labels.get(algo, algo) if extra_labels else algo
        item_w = max(92.0, 34.0 + len(lbl) * 6.5)
        if cx + item_w > x_start + max_width and cx > x_start:
            cx = x_start
            cy += row_h
        out.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx + 18:.1f}" y2="{cy:.1f}" '
            f'stroke="{color}" stroke-width="2.4"/>'
        )
        out.append(_svg_marker(shape, cx + 9.0, cy, 4.0, color))
        out.append(f'<text class="legend" x="{cx + 24:.1f}" y="{cy + 4:.1f}">{_esc(lbl)}</text>')
        cx += item_w + 10.0
    return out, (cy - y) + row_h


# ---------------------------------------------------------------------------
# Chart 1: Coverage over Time (per scenario & overview)
# ---------------------------------------------------------------------------


def render_coverage_over_time_svg(
    cohort: CohortKey,
    loss: float,
    down: int,
    trials: list[TrialRecord],
    stats_by_algo: dict[str, AggStats],
    step_ms: float,
) -> str | None:
    grid = make_time_grid(cohort.seconds, step_ms)
    by_algo: dict[str, list[list[float]]] = defaultdict(list)
    used_jsonl = 0
    used_fallback = 0
    for tr in trials:
        curve = reconstruct_trial_curve(tr, grid)
        if curve is not None:
            by_algo[tr.algorithm].append(curve)
            if tr.first_deliveries_ms is not None:
                used_jsonl += 1
            else:
                used_fallback += 1

    if not by_algo:
        return None

    algos = sorted(by_algo.keys(), key=_algo_sort_key)
    width = 980
    margin_l, margin_r, margin_t, margin_b = 72, 245, 82, 58
    plot_w = width - margin_l - margin_r
    plot_h = 410
    height = margin_t + plot_h + margin_b

    max_t = grid[-1] if grid else cohort.seconds * 1000.0
    x_ticks = _nice_ticks(0.0, max_t, 7)
    x_max = max(max_t, x_ticks[-1]) if x_ticks else max_t

    def sx(t: float) -> float:
        return margin_l + (t / x_max) * plot_w if x_max > 0 else margin_l

    def sy(pct: float) -> float:
        return margin_t + plot_h - (max(0.0, min(100.0, pct)) / 100.0) * plot_h

    body: list[str] = []
    source_note = "nodes.jsonl" if used_jsonl >= used_fallback else "curves.csv"
    avail = trials[0].available
    title = f"Охват во времени — {_scenario_label(loss, down)}"
    subtitle_1 = cohort.label()
    subtitle_2 = (
        f"доступно M={avail} | прогонов={len(trials)} | "
        f"шаг={_fmt_num(step_ms)} мс | источник: {source_note} (медиана и IQR)"
    )
    body.append(f'<text class="title" x="{margin_l}" y="28">{_esc(title)}</text>')
    body.append(f'<text class="subtitle" x="{margin_l}" y="46">{_esc(subtitle_1)}</text>')
    body.append(f'<text class="subtitle" x="{margin_l}" y="62">{_esc(subtitle_2)}</text>')

    # Plot frame & grid
    body.append(
        f'<rect x="{margin_l}" y="{margin_t}" width="{plot_w}" height="{plot_h}" '
        f'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    for yv in (0, 20, 40, 60, 80, 95, 100):
        yy = sy(yv)
        if yv == 95:
            body.append(
                f'<line x1="{margin_l}" y1="{yy:.2f}" x2="{margin_l + plot_w}" y2="{yy:.2f}" '
                f'stroke="#dc2626" stroke-width="1.2" stroke-dasharray="5,4" opacity="0.75"/>'
            )
            body.append(
                f'<text class="tick" x="{margin_l + plot_w - 4}" y="{yy - 4:.2f}" '
                f'text-anchor="end" fill="#dc2626">T95 (95%)</text>'
            )
        else:
            body.append(
                f'<line x1="{margin_l}" y1="{yy:.2f}" x2="{margin_l + plot_w}" y2="{yy:.2f}" '
                f'stroke="#e2e8f0" stroke-width="1"/>'
            )
            body.append(
                f'<text class="tick" x="{margin_l - 8}" y="{yy + 4:.2f}" text-anchor="end">{yv}%</text>'
            )

    for xv in x_ticks:
        if xv < 0 or xv > x_max + 1e-6:
            continue
        xx = sx(xv)
        body.append(
            f'<line x1="{xx:.2f}" y1="{margin_t}" x2="{xx:.2f}" y2="{margin_t + plot_h}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        body.append(
            f'<text class="tick" x="{xx:.2f}" y="{margin_t + plot_h + 18}" text-anchor="middle">{_fmt_num(xv)}</text>'
        )

    body.append(
        f'<text class="axis-label" x="{margin_l + plot_w / 2:.1f}" y="{height - 14}" '
        f'text-anchor="middle">Время от старта прогона (мс)</text>'
    )
    body.append(
        f'<text class="axis-label" transform="rotate(-90 20 {margin_t + plot_h / 2:.1f})" '
        f'x="20" y="{margin_t + plot_h / 2:.1f}" text-anchor="middle">Охват доступных получателей (%)</text>'
    )

    # Shaded IQR bands first, then median lines
    medians_by_algo: dict[str, list[float]] = {}
    for algo in algos:
        curves = by_algo[algo]
        color, _ = _algo_style(algo)
        med: list[float] = []
        p25: list[float] = []
        p75: list[float] = []
        for idx in range(len(grid)):
            vals = sorted(c[idx] for c in curves)
            med.append(_quantile(vals, 0.5))
            p25.append(_quantile(vals, 0.25))
            p75.append(_quantile(vals, 0.75))
        medians_by_algo[algo] = med
        if len(curves) >= 3:
            upper = [f"{sx(t):.2f},{sy(v):.2f}" for t, v in zip(grid, p75)]
            lower = [f"{sx(t):.2f},{sy(v):.2f}" for t, v in reversed(list(zip(grid, p25)))]
            body.append(
                f'<polygon points="{" ".join(upper + lower)}" fill="{color}" opacity="0.13"/>'
            )

    marker_stride = max(1, len(grid) // 10)
    for algo in algos:
        color, shape = _algo_style(algo)
        med = medians_by_algo[algo]
        pts = " ".join(f"{sx(t):.2f},{sy(v):.2f}" for t, v in zip(grid, med))
        body.append(
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.3" stroke-linejoin="round"/>'
        )
        for i in range(0, len(grid), marker_stride):
            body.append(_svg_marker(shape, sx(grid[i]), sy(med[i]), 3.3, color))
        body.append(_svg_marker(shape, sx(grid[-1]), sy(med[-1]), 3.8, color))

    # Right-side legend with summary metrics
    lx = margin_l + plot_w + 18
    ly = margin_t + 8
    body.append(f'<text class="panel-title" x="{lx}" y="{ly}">Алгоритм (финал / T95)</text>')
    ly += 24
    for algo in algos:
        color, shape = _algo_style(algo)
        st = stats_by_algo.get(algo)
        if st:
            t95_txt = f"{st.t95_median:.0f}мс ({st.t95_success_rate_pct:.0f}%)" if st.t95_median is not None else "T95: н/д"
            detail = f"{st.coverage_median:.1f}% | {t95_txt}"
        else:
            detail = f"{medians_by_algo[algo][-1]:.1f}%"
        body.append(
            f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="{color}" stroke-width="2.5"/>'
        )
        body.append(_svg_marker(shape, lx + 9, ly - 4, 3.8, color))
        body.append(f'<text class="legend" x="{lx + 24}" y="{ly}" font-weight="600">{_esc(algo)}</text>')
        body.append(f'<text class="note" x="{lx + 24}" y="{ly + 14}">{_esc(detail)}</text>')
        ly += 38

    return _svg_wrap(width, height, body)


def render_coverage_overview_svg(
    cohort: CohortKey,
    selected_scenarios: list[tuple[float, int]],
    trials_by_sc: dict[tuple[float, int], list[TrialRecord]],
    step_ms: float,
) -> str | None:
    if len(selected_scenarios) < 2:
        return None
    grid = make_time_grid(cohort.seconds, step_ms)
    max_t = grid[-1] if grid else cohort.seconds * 1000.0
    x_ticks = _nice_ticks(0.0, max_t, 5)
    x_max = max(max_t, x_ticks[-1]) if x_ticks else max_t

    cols = 2
    rows_cnt = math.ceil(len(selected_scenarios) / cols)
    cell_w, cell_h = 440, 235
    gap_x, gap_y = 55, 58
    margin_l, margin_t = 64, 78
    width = margin_l + cols * cell_w + (cols - 1) * gap_x + 28
    algos_set: set[str] = set()
    for sc in selected_scenarios:
        for tr in trials_by_sc[sc]:
            algos_set.add(tr.algorithm)
    algos = sorted(algos_set, key=_algo_sort_key)

    legend_lines, legend_h = _draw_legend_row(algos, margin_l, margin_t + rows_cnt * (cell_h + gap_y) - 6, width - margin_l - 28)
    height = int(margin_t + rows_cnt * (cell_h + gap_y) + legend_h + 18)

    body: list[str] = []
    body.append(f'<text class="title" x="{margin_l}" y="28">Динамика охвата по ключевым сценариям (медиана)</text>')
    body.append(f'<text class="subtitle" x="{margin_l}" y="48">{_esc(cohort.label())} | шаг={_fmt_num(step_ms)} мс</text>')

    for idx, (loss, down) in enumerate(selected_scenarios):
        r = idx // cols
        c = idx % cols
        ox = margin_l + c * (cell_w + gap_x)
        oy = margin_t + r * (cell_h + gap_y)

        def sx(t: float, _ox: float = ox) -> float:
            return _ox + (t / x_max) * cell_w if x_max > 0 else _ox

        def sy(pct: float, _oy: float = oy) -> float:
            return _oy + cell_h - (max(0.0, min(100.0, pct)) / 100.0) * cell_h

        body.append(f'<text class="panel-title" x="{ox}" y="{oy - 10}">{_esc(_scenario_label(loss, down))}</text>')
        body.append(
            f'<rect x="{ox}" y="{oy}" width="{cell_w}" height="{cell_h}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
        )
        for yv in (0, 25, 50, 75, 95, 100):
            yy = sy(yv)
            if yv == 95:
                body.append(
                    f'<line x1="{ox}" y1="{yy:.2f}" x2="{ox + cell_w}" y2="{yy:.2f}" '
                    f'stroke="#dc2626" stroke-width="1" stroke-dasharray="4,3" opacity="0.7"/>'
                )
            else:
                body.append(
                    f'<line x1="{ox}" y1="{yy:.2f}" x2="{ox + cell_w}" y2="{yy:.2f}" stroke="#e2e8f0" stroke-width="1"/>'
                )
                body.append(f'<text class="tick" x="{ox - 6}" y="{yy + 3.5:.2f}" text-anchor="end">{yv}%</text>')
        for xv in x_ticks:
            if xv < 0 or xv > x_max + 1e-6:
                continue
            xx = sx(xv)
            body.append(f'<line x1="{xx:.2f}" y1="{oy}" x2="{xx:.2f}" y2="{oy + cell_h}" stroke="#e2e8f0" stroke-width="1"/>')
            body.append(f'<text class="tick" x="{xx:.2f}" y="{oy + cell_h + 15}" text-anchor="middle">{_fmt_num(xv)}</text>')
        body.append(
            f'<text class="note" x="{ox + cell_w / 2:.1f}" y="{oy + cell_h + 30}" text-anchor="middle">Время (мс)</text>'
        )

        by_algo: dict[str, list[list[float]]] = defaultdict(list)
        for tr in trials_by_sc[(loss, down)]:
            curve = reconstruct_trial_curve(tr, grid)
            if curve is not None:
                by_algo[tr.algorithm].append(curve)
        for algo in sorted(by_algo.keys(), key=_algo_sort_key):
            color, shape = _algo_style(algo)
            curves = by_algo[algo]
            med = [_quantile(sorted(cv[i] for cv in curves), 0.5) for i in range(len(grid))]
            pts = " ".join(f"{sx(t):.2f},{sy(v):.2f}" for t, v in zip(grid, med))
            body.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.0"/>')
            body.append(_svg_marker(shape, sx(grid[-1]), sy(med[-1]), 3.0, color))

    body.extend(legend_lines)
    return _svg_wrap(width, height, body)


# ---------------------------------------------------------------------------
# Charts 2 & 3: T95 + T95 Success Rate vs X (Loss or Down) + Coverage vs X
# ---------------------------------------------------------------------------


def render_t95_and_success_vs_x_svg(
    *,
    cohort: CohortKey,
    x_values: list[float],
    stats_lookup: dict[tuple[float, str], AggStats],
    algos: list[str],
    x_title: str,
    x_formatter: Any,
    title: str,
    subtitle_extra: str,
) -> str:
    width = 980
    margin_l, margin_r = 76, 36
    plot_w = width - margin_l - margin_r
    top_y, top_h = 92, 250
    bot_y, bot_h = 396, 200

    legend_lines, legend_h = _draw_legend_row(algos, margin_l, bot_y + bot_h + 52, plot_w)
    height = int(bot_y + bot_h + 52 + legend_h + 26)

    x_min = min(x_values)
    x_max = max(x_values)
    x_pad = (x_max - x_min) * 0.06 if x_max > x_min else 1.0
    dom_x0, dom_x1 = x_min - x_pad, x_max + x_pad

    def sx(x: float) -> float:
        return margin_l + ((x - dom_x0) / (dom_x1 - dom_x0)) * plot_w

    t95_vals: list[float] = []
    for x in x_values:
        for algo in algos:
            st = stats_lookup.get((x, algo))
            if st and st.t95_median is not None:
                t95_vals.append(st.t95_median)
                if st.t95_p75 is not None:
                    t95_vals.append(st.t95_p75)

    y_t95_max = max(t95_vals) * 1.12 if t95_vals else cohort.seconds * 1000.0
    if y_t95_max <= 0:
        y_t95_max = 100.0
    t95_ticks = _nice_ticks(0.0, y_t95_max, 5)
    y_t95_top = max(y_t95_max, t95_ticks[-1])

    def sy_top(v: float) -> float:
        return top_y + top_h - (max(0.0, v) / y_t95_top) * top_h

    def sy_bot(pct: float) -> float:
        return bot_y + bot_h - (max(0.0, min(100.0, pct)) / 100.0) * bot_h

    body: list[str] = []
    body.append(f'<text class="title" x="{margin_l}" y="28">{_esc(title)}</text>')
    body.append(
        f'<text class="subtitle" x="{margin_l}" y="46">'
        f'{_esc(cohort.label())} | {_esc(subtitle_extra)}</text>'
    )
    body.append(
        f'<text class="subtitle" x="{margin_l}" y="62">'
        f'Разрыв линии на верхнем графике означает 0% успеха T95 (порог не достигнут ни в одном прогоне)</text>'
    )

    # Top panel: Median T95 (ms)
    body.append(f'<text class="panel-title" x="{margin_l}" y="{top_y - 10}">Медиана T95 среди достигших (мс, усы P25–P75)</text>')
    body.append(
        f'<rect x="{margin_l}" y="{top_y}" width="{plot_w}" height="{top_h}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    for yv in t95_ticks:
        if yv < 0 or yv > y_t95_top + 1e-6:
            continue
        yy = sy_top(yv)
        body.append(f'<line x1="{margin_l}" y1="{yy:.2f}" x2="{margin_l + plot_w}" y2="{yy:.2f}" stroke="#e2e8f0" stroke-width="1"/>')
        body.append(f'<text class="tick" x="{margin_l - 8}" y="{yy + 4:.2f}" text-anchor="end">{_fmt_num(yv)}</text>')

    for xv in x_values:
        xx = sx(xv)
        body.append(f'<line x1="{xx:.2f}" y1="{top_y}" x2="{xx:.2f}" y2="{top_y + top_h}" stroke="#e2e8f0" stroke-width="1"/>')
        body.append(f'<text class="tick" x="{xx:.2f}" y="{top_y + top_h + 16}" text-anchor="middle">{_esc(x_formatter(xv))}</text>')

    body.append(
        f'<text class="axis-label" transform="rotate(-90 22 {top_y + top_h / 2:.1f})" '
        f'x="22" y="{top_y + top_h / 2:.1f}" text-anchor="middle">T95 (мс)</text>'
    )

    if not t95_vals:
        body.append(
            f'<text class="panel-title" x="{margin_l + plot_w / 2:.1f}" y="{top_y + top_h / 2:.1f}" '
            f'text-anchor="middle" fill="#64748b">Порог T95 не достигнут ни в одном прогоне</text>'
        )
    else:
        for algo in algos:
            color, shape = _algo_style(algo)
            segment: list[tuple[float, float]] = []
            for xv in x_values:
                st = stats_lookup.get((xv, algo))
                if st and st.t95_median is not None:
                    px, py = sx(xv), sy_top(st.t95_median)
                    segment.append((px, py))
                    if st.t95_p25 is not None and st.t95_p75 is not None and st.t95_success_count >= 3:
                        y_lo, y_hi = sy_top(st.t95_p25), sy_top(st.t95_p75)
                        body.append(
                            f'<line x1="{px:.2f}" y1="{y_lo:.2f}" x2="{px:.2f}" y2="{y_hi:.2f}" '
                            f'stroke="{color}" stroke-width="1.3" opacity="0.65"/>'
                        )
                        body.append(
                            f'<line x1="{px - 3.5:.2f}" y1="{y_lo:.2f}" x2="{px + 3.5:.2f}" y2="{y_lo:.2f}" '
                            f'stroke="{color}" stroke-width="1.2" opacity="0.65"/>'
                        )
                        body.append(
                            f'<line x1="{px - 3.5:.2f}" y1="{y_hi:.2f}" x2="{px + 3.5:.2f}" y2="{y_hi:.2f}" '
                            f'stroke="{color}" stroke-width="1.2" opacity="0.65"/>'
                        )
                else:
                    if len(segment) >= 2:
                        pts = " ".join(f"{px:.2f},{py:.2f}" for px, py in segment)
                        body.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.2"/>')
                    segment = []
            if len(segment) >= 2:
                pts = " ".join(f"{px:.2f},{py:.2f}" for px, py in segment)
                body.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.2"/>')
            for xv in x_values:
                st = stats_lookup.get((xv, algo))
                if st and st.t95_median is not None:
                    body.append(_svg_marker(shape, sx(xv), sy_top(st.t95_median), 4.2, color))

    # Bottom panel: T95 Success Rate (%)
    body.append(f'<text class="panel-title" x="{margin_l}" y="{bot_y - 10}">Доля действительных прогонов с достигнутым T95 (%)</text>')
    body.append(
        f'<rect x="{margin_l}" y="{bot_y}" width="{plot_w}" height="{bot_h}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    for yv in (0, 25, 50, 75, 100):
        yy = sy_bot(yv)
        body.append(f'<line x1="{margin_l}" y1="{yy:.2f}" x2="{margin_l + plot_w}" y2="{yy:.2f}" stroke="#e2e8f0" stroke-width="1"/>')
        body.append(f'<text class="tick" x="{margin_l - 8}" y="{yy + 4:.2f}" text-anchor="end">{yv}%</text>')

    for xv in x_values:
        xx = sx(xv)
        body.append(f'<line x1="{xx:.2f}" y1="{bot_y}" x2="{xx:.2f}" y2="{bot_y + bot_h}" stroke="#e2e8f0" stroke-width="1"/>')
        body.append(f'<text class="tick" x="{xx:.2f}" y="{bot_y + bot_h + 16}" text-anchor="middle">{_esc(x_formatter(xv))}</text>')

    body.append(
        f'<text class="axis-label" x="{margin_l + plot_w / 2:.1f}" y="{bot_y + bot_h + 36}" '
        f'text-anchor="middle">{_esc(x_title)}</text>'
    )
    body.append(
        f'<text class="axis-label" transform="rotate(-90 22 {bot_y + bot_h / 2:.1f})" '
        f'x="22" y="{bot_y + bot_h / 2:.1f}" text-anchor="middle">Успех T95 (%)</text>'
    )

    for algo in algos:
        color, shape = _algo_style(algo)
        pts_list: list[tuple[float, float]] = []
        for xv in x_values:
            st = stats_lookup.get((xv, algo))
            if st is not None:
                pts_list.append((sx(xv), sy_bot(st.t95_success_rate_pct)))
        if len(pts_list) >= 2:
            pts = " ".join(f"{px:.2f},{py:.2f}" for px, py in pts_list)
            body.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        for px, py in pts_list:
            body.append(_svg_marker(shape, px, py, 4.0, color))

    body.extend(legend_lines)
    return _svg_wrap(width, height, body)


def render_coverage_vs_x_svg(
    *,
    cohort: CohortKey,
    x_values: list[float],
    stats_lookup: dict[tuple[float, str], AggStats],
    algos: list[str],
    x_title: str,
    x_formatter: Any,
    title: str,
    subtitle_extra: str,
) -> str:
    width = 960
    margin_l, margin_r, margin_t = 76, 36, 74
    plot_w = width - margin_l - margin_r
    plot_h = 340
    legend_lines, legend_h = _draw_legend_row(algos, margin_l, margin_t + plot_h + 52, plot_w)
    height = int(margin_t + plot_h + 52 + legend_h + 22)

    x_min, x_max = min(x_values), max(x_values)
    x_pad = (x_max - x_min) * 0.06 if x_max > x_min else 1.0
    dom_x0, dom_x1 = x_min - x_pad, x_max + x_pad

    def sx(x: float) -> float:
        return margin_l + ((x - dom_x0) / (dom_x1 - dom_x0)) * plot_w

    def sy(pct: float) -> float:
        return margin_t + plot_h - (max(0.0, min(100.0, pct)) / 100.0) * plot_h

    body: list[str] = []
    body.append(f'<text class="title" x="{margin_l}" y="28">{_esc(title)}</text>')
    body.append(f'<text class="subtitle" x="{margin_l}" y="48">{_esc(cohort.label())} | {_esc(subtitle_extra)}</text>')
    body.append(
        f'<rect x="{margin_l}" y="{margin_t}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    for yv in (0, 20, 40, 60, 80, 95, 100):
        yy = sy(yv)
        if yv == 95:
            body.append(
                f'<line x1="{margin_l}" y1="{yy:.2f}" x2="{margin_l + plot_w}" y2="{yy:.2f}" '
                f'stroke="#dc2626" stroke-width="1.2" stroke-dasharray="5,4" opacity="0.75"/>'
            )
        else:
            body.append(f'<line x1="{margin_l}" y1="{yy:.2f}" x2="{margin_l + plot_w}" y2="{yy:.2f}" stroke="#e2e8f0" stroke-width="1"/>')
            body.append(f'<text class="tick" x="{margin_l - 8}" y="{yy + 4:.2f}" text-anchor="end">{yv}%</text>')
    for xv in x_values:
        xx = sx(xv)
        body.append(f'<line x1="{xx:.2f}" y1="{margin_t}" x2="{xx:.2f}" y2="{margin_t + plot_h}" stroke="#e2e8f0" stroke-width="1"/>')
        body.append(f'<text class="tick" x="{xx:.2f}" y="{margin_t + plot_h + 16}" text-anchor="middle">{_esc(x_formatter(xv))}</text>')

    body.append(
        f'<text class="axis-label" x="{margin_l + plot_w / 2:.1f}" y="{margin_t + plot_h + 36}" text-anchor="middle">{_esc(x_title)}</text>'
    )
    body.append(
        f'<text class="axis-label" transform="rotate(-90 22 {margin_t + plot_h / 2:.1f})" '
        f'x="22" y="{margin_t + plot_h / 2:.1f}" text-anchor="middle">Медианный охват (%)</text>'
    )

    for algo in algos:
        color, shape = _algo_style(algo)
        pts_list: list[tuple[float, float]] = []
        for xv in x_values:
            st = stats_lookup.get((xv, algo))
            if st is not None:
                px, py = sx(xv), sy(st.coverage_median)
                pts_list.append((px, py))
                if st.trials >= 3:
                    y_lo, y_hi = sy(st.coverage_p25), sy(st.coverage_p75)
                    body.append(
                        f'<line x1="{px:.2f}" y1="{y_lo:.2f}" x2="{px:.2f}" y2="{y_hi:.2f}" '
                        f'stroke="{color}" stroke-width="1.3" opacity="0.6"/>'
                    )
        if len(pts_list) >= 2:
            pts = " ".join(f"{px:.2f},{py:.2f}" for px, py in pts_list)
            body.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        for px, py in pts_list:
            body.append(_svg_marker(shape, px, py, 4.0, color))

    body.extend(legend_lines)
    return _svg_wrap(width, height, body)


# ---------------------------------------------------------------------------
# Chart 4: Grouped Bar Comparison (Combined Faults / Multi-Scenario)
# ---------------------------------------------------------------------------


def render_scenario_bars_svg(
    *,
    cohort: CohortKey,
    scenarios: list[tuple[float, int]],
    stats_lookup: dict[tuple[float, int, str], AggStats],
    algos: list[str],
    title: str,
    subtitle_extra: str,
) -> str:
    n_sc = len(scenarios)
    n_al = len(algos)
    margin_l, margin_r = 72, 28
    group_w = max(130, n_al * 19 + 24)
    plot_w = max(760, n_sc * group_w)
    width = margin_l + plot_w + margin_r

    p1_y, p1_h = 78, 170
    p2_y, p2_h = 292, 160
    p3_y, p3_h = 496, 180

    legend_lines, legend_h = _draw_legend_row(algos, margin_l, p3_y + p3_h + 44, plot_w)
    height = int(p3_y + p3_h + 44 + legend_h + 20)

    t95_vals = [
        st.t95_median
        for sc in scenarios
        for a in algos
        if (st := stats_lookup.get((sc[0], sc[1], a))) is not None and st.t95_median is not None
    ]
    t95_max = max(t95_vals) * 1.15 if t95_vals else cohort.seconds * 1000.0
    if t95_max <= 0:
        t95_max = 100.0
    t95_ticks = _nice_ticks(0.0, t95_max, 5)
    t95_top = max(t95_max, t95_ticks[-1])

    body: list[str] = []
    body.append(f'<text class="title" x="{margin_l}" y="28">{_esc(title)}</text>')
    body.append(f'<text class="subtitle" x="{margin_l}" y="48">{_esc(cohort.label())} | {_esc(subtitle_extra)}</text>')

    bar_slot = (plot_w / n_sc)
    inner_pad = min(22.0, bar_slot * 0.14)
    usable_w = bar_slot - 2 * inner_pad
    bar_w = max(5.0, (usable_w / max(n_al, 1)) - 2.0)

    panels = [
        (p1_y, p1_h, "Медианный охват (%)", [0, 25, 50, 75, 100], 100.0, "cov"),
        (p2_y, p2_h, "Доля успеха T95 (%)", [0, 25, 50, 75, 100], 100.0, "succ"),
        (p3_y, p3_h, "Медиана T95 среди достигших (мс)", t95_ticks, t95_top, "t95"),
    ]

    for py, ph, ptitle, ticks, vmax, kind in panels:
        body.append(f'<text class="panel-title" x="{margin_l}" y="{py - 9}">{_esc(ptitle)}</text>')
        body.append(f'<rect x="{margin_l}" y="{py}" width="{plot_w}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
        for tv in ticks:
            if tv < 0 or tv > vmax + 1e-6:
                continue
            yy = py + ph - (tv / vmax) * ph
            body.append(f'<line x1="{margin_l}" y1="{yy:.2f}" x2="{margin_l + plot_w}" y2="{yy:.2f}" stroke="#e2e8f0" stroke-width="1"/>')
            suffix = "%" if kind in ("cov", "succ") else ""
            body.append(f'<text class="tick" x="{margin_l - 8}" y="{yy + 3.5:.2f}" text-anchor="end">{_fmt_num(tv)}{suffix}</text>')

        for sc_idx, (loss, down) in enumerate(scenarios):
            gx = margin_l + sc_idx * bar_slot
            if sc_idx > 0:
                body.append(
                    f'<line x1="{gx:.2f}" y1="{py}" x2="{gx:.2f}" y2="{py + ph}" '
                    f'stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,3"/>'
                )
            for a_idx, algo in enumerate(algos):
                st = stats_lookup.get((loss, down, algo))
                if st is None:
                    continue
                color, _ = _algo_style(algo)
                bx = gx + inner_pad + a_idx * (bar_w + 2.0)
                val: float | None
                if kind == "cov":
                    val = st.coverage_median
                elif kind == "succ":
                    val = st.t95_success_rate_pct
                else:
                    val = st.t95_median

                if val is None:
                    body.append(
                        f'<text class="bar-val" x="{bx + bar_w / 2:.1f}" y="{py + ph - 5:.1f}" '
                        f'text-anchor="middle" fill="#94a3b8">–</text>'
                    )
                    continue
                bh = max(1.0, (max(0.0, min(vmax, val)) / vmax) * ph)
                by = py + ph - bh
                body.append(
                    f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bar_w:.2f}" height="{bh:.2f}" '
                    f'fill="{color}" opacity="0.88" rx="1.5"/>'
                )
            if kind == "t95":
                lbl = _scenario_label(loss, down)
                body.append(
                    f'<text class="tick" x="{gx + bar_slot / 2:.1f}" y="{py + ph + 17}" '
                    f'text-anchor="middle">{_esc(lbl)}</text>'
                )

    body.extend(legend_lines)
    return _svg_wrap(width, height, body)


# ---------------------------------------------------------------------------
# Chart 5: Speed (Median T95) vs Message Cost (Mean Sends, log scale)
# ---------------------------------------------------------------------------


def render_speed_vs_sends_svg(
    *,
    cohort: CohortKey,
    rows: list[AggStats],
    title: str,
    subtitle_extra: str,
) -> str:
    width = 980
    margin_l, margin_r, margin_t = 78, 225, 82
    plot_w = width - margin_l - margin_r
    plot_h = 410
    achieved = [r for r in rows if r.t95_median is not None and r.sent_mean > 0]
    unachieved = [r for r in rows if r.t95_median is None]
    margin_b = 104 if unachieved else 74
    height = margin_t + plot_h + margin_b
    algos = sorted({r.algorithm for r in rows}, key=_algo_sort_key)

    body: list[str] = []
    body.append(f'<text class="title" x="{margin_l}" y="28">{_esc(title)}</text>')
    body.append(f'<text class="subtitle" x="{margin_l}" y="46">{_esc(cohort.label())}</text>')
    body.append(
        f'<text class="subtitle" x="{margin_l}" y="62">'
        f'{_esc(subtitle_extra)} | левее и ниже = быстрее и дешевле</text>'
    )
    body.append(
        f'<rect x="{margin_l}" y="{margin_t}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )

    if not achieved:
        body.append(
            f'<text class="panel-title" x="{margin_l + plot_w / 2:.1f}" y="{margin_t + plot_h / 2:.1f}" '
            f'text-anchor="middle" fill="#64748b">Нет прогонов с достигнутым T95 для построения графика</text>'
        )
        return _svg_wrap(width, height, body)

    log_xs = [math.log10(max(r.sent_mean, 0.5)) for r in achieved]
    min_exp = math.floor(min(log_xs))
    max_exp = math.ceil(max(log_xs))
    if max_exp <= min_exp:
        max_exp = min_exp + 1
    dom_x0 = float(min_exp) - 0.15
    dom_x1 = float(max_exp) + 0.2

    t95_max = max(r.t95_median for r in achieved if r.t95_median is not None) * 1.15
    if t95_max <= 0:
        t95_max = 100.0
    y_ticks = _nice_ticks(0.0, t95_max, 6)
    y_top = max(t95_max, y_ticks[-1])

    def sx(sent_val: float) -> float:
        lx = math.log10(max(sent_val, 0.5))
        return margin_l + ((lx - dom_x0) / (dom_x1 - dom_x0)) * plot_w

    def sy(ms_val: float) -> float:
        return margin_t + plot_h - (max(0.0, ms_val) / y_top) * plot_h

    # Log X grid
    for exp in range(min_exp, max_exp + 1):
        val = 10 ** exp
        xx = sx(val)
        body.append(f'<line x1="{xx:.2f}" y1="{margin_t}" x2="{xx:.2f}" y2="{margin_t + plot_h}" stroke="#cbd5e1" stroke-width="1"/>')
        body.append(f'<text class="tick" x="{xx:.2f}" y="{margin_t + plot_h + 18}" text-anchor="middle">{val:,}</text>')
        for mult in (2, 5):
            sub_val = mult * val
            if math.log10(sub_val) <= dom_x1:
                sxx = sx(sub_val)
                body.append(
                    f'<line x1="{sxx:.2f}" y1="{margin_t}" x2="{sxx:.2f}" y2="{margin_t + plot_h}" '
                    f'stroke="#e2e8f0" stroke-width="0.8" stroke-dasharray="2,3"/>'
                )

    for yv in y_ticks:
        if yv < 0 or yv > y_top + 1e-6:
            continue
        yy = sy(yv)
        body.append(f'<line x1="{margin_l}" y1="{yy:.2f}" x2="{margin_l + plot_w}" y2="{yy:.2f}" stroke="#e2e8f0" stroke-width="1"/>')
        body.append(f'<text class="tick" x="{margin_l - 8}" y="{yy + 4:.2f}" text-anchor="end">{_fmt_num(yv)}</text>')

    body.append(
        f'<text class="axis-label" x="{margin_l + plot_w / 2:.1f}" y="{margin_t + plot_h + 42}" '
        f'text-anchor="middle">Среднее число отправок всех узлов (log10 шкала)</text>'
    )
    body.append(
        f'<text class="axis-label" transform="rotate(-90 22 {margin_t + plot_h / 2:.1f})" '
        f'x="22" y="{margin_t + plot_h / 2:.1f}" text-anchor="middle">Медиана T95 среди достигших (мс)</text>'
    )

    cat_shape = {
        "baseline": "circle",
        "loss": "triangle",
        "down": "square",
        "combined": "diamond",
    }
    multi_sc = len({(r.loss, r.down) for r in rows}) > 1

    # Keep one-shot successes distinguishable from points with reliable delivery.
    # Draw rings last so a rare success cannot hide behind an overlapping point.
    for r in sorted(achieved, key=lambda row: -row.t95_success_rate_pct):
        color, algo_shape = _algo_style(r.algorithm)
        shape = cat_shape[_scenario_category(r.loss, r.down)] if multi_sc else algo_shape
        px, py = sx(r.sent_mean), sy(r.t95_median or 0.0)
        partial = multi_sc and r.t95_success_count < r.trials
        hint = (f"{r.algorithm} · {_scenario_label(r.loss, r.down)} · "
                f"T95 {r.t95_median:.2f} мс · {r.t95_success_count}/{r.trials} · "
                f"{r.sent_mean:.1f} отпр.")
        body.append(f"<g><title>{_esc(hint)}</title>")
        body.append(_svg_marker(shape, px, py, 6.8 if partial else 5.2, color))
        if partial:
            body.append(_svg_marker(shape, px, py, 3.0, "#ffffff"))
        body.append("</g>")

    # Right legend
    lx = margin_l + plot_w + 18
    ly = margin_t + 10
    body.append(f'<text class="panel-title" x="{lx}" y="{ly}">Алгоритмы (цвет)</text>')
    ly += 20
    by_algo = {r.algorithm: r for r in rows}
    for algo in algos:
        color, shape = _algo_style(algo)
        body.append(_svg_marker("circle" if multi_sc else shape, lx + 7, ly - 4, 4.5, color))
        body.append(f'<text class="legend" x="{lx + 18}" y="{ly}">{_esc(algo)}</text>')
        ly += 22
        if not multi_sc:
            r = by_algo[algo]
            timing = f"{r.t95_median:.2f} мс" if r.t95_median is not None else "—"
            body.append(f'<text class="note" x="{lx + 18}" y="{ly - 6}">'
                        f'{timing} · {r.sent_mean:.1f} отпр.</text>')
            body.append(f'<text class="note" x="{lx + 18}" y="{ly + 8}">'
                        f'Достигли T95  {r.t95_success_count}/{r.trials}</text>')
            ly += 31

    if multi_sc:
        ly += 12
        body.append(f'<text class="panel-title" x="{lx}" y="{ly}">Тип сценария (форма)</text>')
        ly += 20
        for cat, label in [
            ("baseline", "База (loss=0, down=0)"),
            ("loss", "Потери (loss > 0)"),
            ("down", "Отключения (down > 0)"),
            ("combined", "Совместные сбои"),
        ]:
            body.append(_svg_marker(cat_shape[cat], lx + 7, ly - 4, 4.5, "#334155"))
            body.append(f'<text class="legend" x="{lx + 18}" y="{ly}">{_esc(label)}</text>')
            ly += 22

        if any(r.t95_success_count < r.trials for r in achieved):
            ly += 12
            body.append(f'<text class="panel-title" x="{lx}" y="{ly}">Достижение T95</text>')
            body.append(_svg_marker("circle", lx + 7, ly + 16, 5, "#334155"))
            body.append(f'<text class="legend" x="{lx + 18}" y="{ly + 20}">Во всех прогонах</text>')
            body.append(_svg_marker("circle", lx + 7, ly + 38, 6.8, "#334155"))
            body.append(_svg_marker("circle", lx + 7, ly + 38, 3, "#ffffff"))
            body.append(f'<text class="legend" x="{lx + 18}" y="{ly + 42}">В части прогонов</text>')

    if unachieved:
        counts_by_algo: dict[str, int] = defaultdict(int)
        for r in unachieved:
            counts_by_algo[r.algorithm] += 1
        ordered_algos = sorted(counts_by_algo.keys(), key=_algo_sort_key)
        line1 = (
            f"Не показаны точки без достигнутого T95 (0% успеха): "
            f"{len(unachieved)} из {len(rows)} — подробнее в summary_by_scenario.csv."
        )
        if multi_sc:
            breakdown = ", ".join(f"{a}: {counts_by_algo[a]}" for a in ordered_algos)
            line2 = f"Пропуски T95 по алгоритмам: {breakdown}"
        else:
            line2 = f"Алгоритмы без T95: {', '.join(ordered_algos)}"
        max_chars = 128
        if len(line2) > max_chars:
            line2 = line2[: max_chars - 1].rstrip(", ") + "…"
        body.append(f'<text class="note" x="{margin_l}" y="{height - 26}">{_esc(line1)}</text>')
        body.append(f'<text class="note" x="{margin_l}" y="{height - 10}">{_esc(line2)}</text>')

    return _svg_wrap(width, height, body)


# ---------------------------------------------------------------------------
# Summary CSV & HTML Gallery Writers
# ---------------------------------------------------------------------------


SUMMARY_COLUMNS = [
    "mode",
    "nodes",
    "seconds",
    "fanout",
    "interval_ms",
    "group_size",
    "delay_ms",
    "loss",
    "down",
    "algorithm",
    "trials",
    "available",
    "delivered_mean",
    "coverage_pct_median",
    "coverage_pct_mean",
    "t50_ms_median",
    "t95_ms_median",
    "t95_success_count",
    "t95_success_rate_pct",
    "t99_ms_median",
    "t100_ms_median",
    "t100_success_rate_pct",
    "source_sent_mean",
    "sent_mean",
    "sent_median",
    "queries_mean",
    "bytes_sent_mean",
    "duplicates_mean",
    "dropped_mean",
    "socket_errors_sum",
    "arp_mode",
]


def _fmt_csv_opt(val: float | None, digits: int = 3) -> str:
    if val is None or not math.isfinite(val):
        return ""
    return f"{val:.{digits}f}"


def write_summary_csv(path: Path, rows: list[AggStats]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(SUMMARY_COLUMNS)
        for r in rows:
            writer.writerow(
                [
                    r.cohort.mode,
                    r.cohort.nodes,
                    _fmt_num(r.cohort.seconds),
                    "" if r.cohort.fanout is None else r.cohort.fanout,
                    "" if r.cohort.interval_ms is None else _fmt_num(r.cohort.interval_ms),
                    "" if r.cohort.group_size is None else r.cohort.group_size,
                    "" if r.cohort.delay_ms is None else _fmt_num(r.cohort.delay_ms),
                    _fmt_num(r.loss),
                    r.down,
                    r.algorithm,
                    r.trials,
                    r.available,
                    f"{r.delivered_mean:.2f}",
                    f"{r.coverage_median:.2f}",
                    f"{r.coverage_mean:.2f}",
                    _fmt_csv_opt(r.t50_median, 2),
                    _fmt_csv_opt(r.t95_median, 2),
                    r.t95_success_count,
                    f"{r.t95_success_rate_pct:.2f}",
                    _fmt_csv_opt(r.t99_median, 2),
                    _fmt_csv_opt(r.t100_median, 2),
                    f"{r.t100_success_rate_pct:.2f}",
                    f"{r.source_sent_mean:.2f}",
                    f"{r.sent_mean:.2f}",
                    f"{r.sent_median:.2f}",
                    f"{r.queries_mean:.2f}",
                    f"{r.bytes_sent_mean:.1f}",
                    f"{r.duplicates_mean:.2f}",
                    f"{r.dropped_mean:.2f}",
                    f"{r.socket_errors_sum:.0f}",
                    r.cohort.arp_mode,
                ]
            )


def write_cohort_html(
    path: Path,
    cohort: CohortKey,
    chart_files: list[tuple[str, str]],
    rows: list[AggStats],
    series_count: int,
) -> None:
    sections = []
    for title, fname in chart_files:
        sections.append(
            f'<div class="card"><h3>{_esc(title)}</h3>'
            f'<a href="{_esc(fname)}"><img src="{_esc(fname)}" alt="{_esc(title)}"/></a></div>'
        )
    table_rows = []
    for r in rows:
        t95_str = f"{r.t95_median:.1f}" if r.t95_median is not None else "—"
        t100_str = f"{r.t100_median:.1f}" if r.t100_median is not None else "—"
        table_rows.append(
            "<tr>"
            f"<td>{_esc(_scenario_label(r.loss, r.down))}</td>"
            f"<td><code>{_esc(r.algorithm)}</code></td>"
            f"<td>{r.trials}</td>"
            f"<td>{r.delivered_mean:.2f}/{r.available} ({r.coverage_mean:.2f}%)</td>"
            f"<td>{t95_str}</td>"
            f"<td>{r.t95_success_count}/{r.trials} ({r.t95_success_rate_pct:.0f}%)</td>"
            f"<td>{t100_str}</td>"
            f"<td>{r.source_sent_mean:.1f}</td>"
            f"<td>{r.sent_mean:.1f}</td>"
            f"<td>{r.dropped_mean:.1f}</td>"
            f"<td>{r.socket_errors_sum:.0f}</td>"
            "</tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>UDP Lab Plots — {_esc(cohort.slug())}</title>
<style>
  body {{ font-family: {FONT_FAMILY}; margin: 24px; background: #f8fafc; color: #0f172a; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #dbeafe; color: #1e40af; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; margin: 18px 0; }}
  .card img {{ max-width: 100%; height: auto; display: block; }}
  .table-scroll {{ overflow-x: auto; }}
  @media (max-width: 600px) {{
    body {{ margin: 12px; }}
    .card {{ padding: 8px; }}
    h1 {{ font-size: 24px; }}
  }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; font-size: 13px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 6px 8px; text-align: right; }}
  th:nth-child(1), td:nth-child(1), th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ background: #f1f5f9; }}
</style>
</head>
<body>
  <p><a href="../index.html">&larr; Все когорты</a></p>
  <h1>UDP Lab — Графики и сводка</h1>
  <p><span class="badge">{_esc(cohort.mode)}</span> {_esc(cohort.label())} | серий: {series_count} | <a href="summary_by_scenario.csv">summary_by_scenario.csv</a></p>
  {"".join(sections)}
  <h2>Сводная таблица по сценариям</h2>
  <p>Охват в таблице усреднён по всем прогонам. Кривые показывают медиану охвата. Времена рассчитаны только по прогонам, достигшим соответствующего порога.</p>
  <div class="table-scroll">
  <table>
    <thead>
      <tr>
        <th>Сценарий</th><th>Алгоритм</th><th>Прогоны</th><th>Доставлено в среднем (охват, %)</th>
        <th>T95 мед. (мс)</th><th>Успех T95</th><th>T100 мед. (мс)</th>
        <th>Отпр. источника</th><th>Отпр. всего</th><th>Потери (drop)</th><th>Ошибки сокетов</th>
      </tr>
    </thead>
    <tbody>{"".join(table_rows)}</tbody>
  </table>
  </div>
</body>
</html>
"""
    path.write_text(doc, encoding="utf-8")


def write_root_index_html(
    path: Path,
    cohorts_meta: list[tuple[CohortKey, int, int, int]],
) -> None:
    items = []
    for cohort, n_series, n_trials, n_charts in cohorts_meta:
        slug = cohort.slug()
        items.append(
            f"<tr>"
            f'<td><a href="{_esc(slug)}/index.html"><strong>{_esc(slug)}</strong></a></td>'
            f"<td><code>{_esc(cohort.mode)}</code></td>"
            f"<td>{_esc(cohort.label())}</td>"
            f"<td>{n_series}</td>"
            f"<td>{n_trials}</td>"
            f"<td>{n_charts}</td>"
            f"</tr>"
        )
    doc = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>UDP Lab — Индекс графиков</title>
<style>
  body {{ font-family: {FONT_FAMILY}; margin: 24px; background: #f8fafc; color: #0f172a; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; font-size: 14px; }}
  .table-scroll {{ overflow-x: auto; }}
  @media (max-width: 600px) {{
    body {{ margin: 12px; }}
    h1 {{ font-size: 24px; }}
  }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
  th {{ background: #f1f5f9; }}
</style>
</head>
<body>
  <h1>UDP Lab — Результаты и графики по когортам</h1>
  <p>Результаты разделены по режимам и параметрам. <a href="summary_all_cohorts.csv">Сводная таблица всех серий</a></p>
  <div class="table-scroll">
  <table>
    <thead>
      <tr><th>Когорта</th><th>Режим</th><th>Параметры</th><th>Серий</th><th>Прогонов</th><th>Графиков SVG</th></tr>
    </thead>
    <tbody>{"".join(items)}</tbody>
  </table>
  </div>
</body>
</html>
"""
    path.write_text(doc, encoding="utf-8")


# ---------------------------------------------------------------------------
# Cohort Orchestration & CLI
# ---------------------------------------------------------------------------


def generate_cohort_outputs(
    cohort: CohortKey,
    trials: list[TrialRecord],
    out_root: Path,
    step_ms: float,
) -> tuple[list[AggStats], int]:
    cohort_dir = out_root / cohort.slug()
    cohort_dir.mkdir(parents=True, exist_ok=True)

    agg_rows = aggregate_cohort(cohort, trials)
    write_summary_csv(cohort_dir / "summary_by_scenario.csv", agg_rows)

    algos = sorted({r.algorithm for r in agg_rows}, key=_algo_sort_key)
    stats_lookup = {(r.loss, r.down, r.algorithm): r for r in agg_rows}

    trials_by_sc: dict[tuple[float, int], list[TrialRecord]] = defaultdict(list)
    for tr in trials:
        trials_by_sc[(tr.loss, tr.down)].append(tr)
    all_scenarios = sorted(trials_by_sc.keys())

    chart_files: list[tuple[str, str]] = []

    # 1. Coverage over time per scenario
    for loss, down in all_scenarios:
        sc_stats = {a: stats_lookup[(loss, down, a)] for a in algos if (loss, down, a) in stats_lookup}
        svg = render_coverage_over_time_svg(
            cohort, loss, down, trials_by_sc[(loss, down)], sc_stats, step_ms
        )
        if svg is not None:
            fname = f"coverage_time_{_scenario_slug(loss, down)}.svg"
            (cohort_dir / fname).write_text(svg, encoding="utf-8")
            chart_files.append((f"Охват во времени: {_scenario_label(loss, down)}", fname))

    # 1b. Coverage overview grid (up to 4 representative scenarios)
    if len(all_scenarios) >= 2:
        picked: list[tuple[float, int]] = []
        for candidate in [
            (0.0, 0),
            max((s for s in all_scenarios if s[1] == 0 and s[0] > 0), default=None),
            max((s for s in all_scenarios if s[0] == 0 and s[1] > 0), default=None),
            max((s for s in all_scenarios if s[0] > 0 and s[1] > 0), default=None),
        ]:
            if candidate is not None and candidate in trials_by_sc and candidate not in picked:
                picked.append(candidate)
        for s in all_scenarios:
            if len(picked) >= 4:
                break
            if s not in picked:
                picked.append(s)
        ov_svg = render_coverage_overview_svg(cohort, picked, trials_by_sc, step_ms)
        if ov_svg is not None:
            fname = "coverage_time_overview.svg"
            (cohort_dir / fname).write_text(ov_svg, encoding="utf-8")
            chart_files.insert(0, ("Обзор динамики охвата по ключевым сценариям", fname))

    # 2. Loss sweep (down == 0, >= 2 loss values)
    loss_scenarios = sorted(loss for loss, down in all_scenarios if down == 0)
    if len(loss_scenarios) >= 2:
        loss_lookup = {
            (r.loss, r.algorithm): r for r in agg_rows if r.down == 0
        }
        svg_t95_loss = render_t95_and_success_vs_x_svg(
            cohort=cohort,
            x_values=loss_scenarios,
            stats_lookup=loss_lookup,
            algos=algos,
            x_title="Вероятность потерь пакетов (--loss)",
            x_formatter=lambda v: f"{_fmt_num(round(v * 100, 4))}%",
            title="Влияние потерь пакетов на T95 и долю успеха (down=0)",
            subtitle_extra="отключений F=0",
        )
        (cohort_dir / "t95_and_success_vs_loss.svg").write_text(svg_t95_loss, encoding="utf-8")
        chart_files.append(("T95 и доля успеха при потерях пакетов", "t95_and_success_vs_loss.svg"))

        svg_cov_loss = render_coverage_vs_x_svg(
            cohort=cohort,
            x_values=loss_scenarios,
            stats_lookup=loss_lookup,
            algos=algos,
            x_title="Вероятность потерь пакетов (--loss)",
            x_formatter=lambda v: f"{_fmt_num(round(v * 100, 4))}%",
            title="Влияние потерь пакетов на итоговый охват (down=0)",
            subtitle_extra="медиана и IQR, отключений F=0",
        )
        (cohort_dir / "coverage_vs_loss.svg").write_text(svg_cov_loss, encoding="utf-8")
        chart_files.append(("Итоговый охват при потерях пакетов", "coverage_vs_loss.svg"))

    # 3. Down nodes sweep (loss == 0, >= 2 down values)
    down_scenarios = sorted(float(down) for loss, down in all_scenarios if loss == 0)
    if len(down_scenarios) >= 2:
        down_lookup = {
            (float(r.down), r.algorithm): r for r in agg_rows if r.loss == 0
        }
        svg_t95_down = render_t95_and_success_vs_x_svg(
            cohort=cohort,
            x_values=down_scenarios,
            stats_lookup=down_lookup,
            algos=algos,
            x_title="Число отключённых получателей (--down F)",
            x_formatter=lambda v: str(int(round(v))),
            title="Влияние отключённых узлов на T95 и долю успеха (loss=0%)",
            subtitle_extra="потери 0%",
        )
        (cohort_dir / "t95_and_success_vs_down.svg").write_text(svg_t95_down, encoding="utf-8")
        chart_files.append(("T95 и доля успеха при отключениях узлов", "t95_and_success_vs_down.svg"))

        svg_cov_down = render_coverage_vs_x_svg(
            cohort=cohort,
            x_values=down_scenarios,
            stats_lookup=down_lookup,
            algos=algos,
            x_title="Число отключённых получателей (--down F)",
            x_formatter=lambda v: str(int(round(v))),
            title="Влияние отключённых узлов на итоговый охват (loss=0%)",
            subtitle_extra="медиана и IQR, потери 0%",
        )
        (cohort_dir / "coverage_vs_down.svg").write_text(svg_cov_down, encoding="utf-8")
        chart_files.append(("Итоговый охват при отключениях узлов", "coverage_vs_down.svg"))

    # 4. Combined faults comparison (and baseline reference if present)
    combined_scenarios = [sc for sc in all_scenarios if sc[0] > 0 and sc[1] > 0]
    if combined_scenarios:
        bar_scenarios = ([(0.0, 0)] if (0.0, 0) in trials_by_sc else []) + combined_scenarios
        svg_comb = render_scenario_bars_svg(
            cohort=cohort,
            scenarios=bar_scenarios,
            stats_lookup=stats_lookup,
            algos=algos,
            title="Совместное влияние потерь и отключений (сравнение с базой)",
            subtitle_extra="охват, доля успеха T95 и медиана T95",
        )
        (cohort_dir / "combined_faults_comparison.svg").write_text(svg_comb, encoding="utf-8")
        chart_files.append(("Совместные отказы (потери + отключения)", "combined_faults_comparison.svg"))
    elif len(all_scenarios) >= 2:
        svg_all = render_scenario_bars_svg(
            cohort=cohort,
            scenarios=all_scenarios,
            stats_lookup=stats_lookup,
            algos=algos,
            title="Сравнение алгоритмов по всем сценариям когорты",
            subtitle_extra="охват, доля успеха T95 и медиана T95",
        )
        (cohort_dir / "scenarios_comparison.svg").write_text(svg_all, encoding="utf-8")
        chart_files.append(("Сравнение алгоритмов по сценариям", "scenarios_comparison.svg"))

    # 5. Speed (T95) vs Sends cost
    baseline_rows = [r for r in agg_rows if r.loss == 0 and r.down == 0]
    if baseline_rows:
        svg_cost_base = render_speed_vs_sends_svg(
            cohort=cohort,
            rows=baseline_rows,
            title="Зависимость скорости (T95) от числа отправок — Базовый сценарий",
            subtitle_extra="loss=0%, down=0",
        )
        (cohort_dir / "speed_vs_sends_baseline.svg").write_text(svg_cost_base, encoding="utf-8")
        chart_files.append(("Скорость (T95) vs отправки — База", "speed_vs_sends_baseline.svg"))

    if len(all_scenarios) > 1 or not baseline_rows:
        svg_cost_all = render_speed_vs_sends_svg(
            cohort=cohort,
            rows=agg_rows,
            title="Зависимость скорости (T95) от числа отправок — Все сценарии",
            subtitle_extra=f"сценариев: {len(all_scenarios)}",
        )
        (cohort_dir / "speed_vs_sends_all.svg").write_text(svg_cost_all, encoding="utf-8")
        chart_files.append(("Скорость (T95) vs отправки — Все сценарии", "speed_vs_sends_all.svg"))

    series_count = len({tr.series_dir.resolve() for tr in trials})
    write_cohort_html(cohort_dir / "index.html", cohort, chart_files, agg_rows, series_count)
    return agg_rows, len(chart_files)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate SVG analysis plots from UDP Lab results (stdlib only, separates modes & params)."
    )
    parser.add_argument(
        "results_dir",
        type=Path,
        nargs="?",
        default=Path("results"),
        help="Path to results directory, single series directory, or matrix manifest .json (default: results).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Matrix manifest JSON from scripts/matrix.py: plot ONLY series dirs of that single matrix run.",
    )
    parser.add_argument(
        "--series",
        type=Path,
        nargs="+",
        default=None,
        help="Explicit series directory names (relative to results_dir) or paths to plot.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for generated SVGs and summaries (default: <results_dir>/plots).",
    )
    parser.add_argument(
        "--step-ms",
        type=float,
        default=25.0,
        help="Time step in ms for reconstructing coverage curves from nodes.jsonl (default: 25).",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "native", "emulated"),
        default="all",
        help="Optional mode filter (modes are always plotted in separate cohort directories).",
    )
    parser.add_argument(
        "--interval-ms",
        type=float,
        default=None,
        help="Optional filter: include only series with this tick interval_ms.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="Optional filter: include only series with this window length in seconds.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not math.isfinite(args.step_ms) or args.step_ms <= 0:
        print(f"Error: --step-ms must be finite and > 0, got {args.step_ms}", file=sys.stderr)
        return 2
    if args.interval_ms is not None and (not math.isfinite(args.interval_ms) or args.interval_ms <= 0):
        print(f"Error: --interval-ms must be finite and > 0, got {args.interval_ms}", file=sys.stderr)
        return 2
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        print(f"Error: --seconds must be finite and > 0, got {args.seconds}", file=sys.stderr)
        return 2

    manifest_path = args.manifest
    results_dir = args.results_dir

    # Convenience: allow passing a matrix manifest JSON as positional argument
    if manifest_path is None and results_dir.is_file() and results_dir.suffix.lower() == ".json":
        manifest_path = results_dir
        results_dir = (
            manifest_path.parent.parent
            if manifest_path.parent.name == "_matrix_manifests"
            else manifest_path.parent
        )

    if manifest_path is not None and args.series is not None:
        print("Error: --manifest and --series are mutually exclusive", file=sys.stderr)
        return 2

    explicit_dirs: list[Path] | None = None
    if manifest_path is not None:
        if not manifest_path.is_file():
            print(f"Error: manifest file not found: {manifest_path}", file=sys.stderr)
            return 2
        try:
            explicit_dirs = discover_series_from_manifest(
                manifest_path, results_dir if results_dir.is_dir() else None
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"Error reading manifest {manifest_path}: {exc}", file=sys.stderr)
            return 2
        if not explicit_dirs:
            print(f"Error: no valid completed series directories found in manifest {manifest_path}", file=sys.stderr)
            return 1
    elif args.series is not None:
        try:
            explicit_dirs = resolve_explicit_series(args.series, results_dir)
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        if not explicit_dirs:
            print("Error: none of the specified --series directories contain runs.csv", file=sys.stderr)
            return 1
    else:
        if not results_dir.exists():
            print(f"Error: results directory not found: {results_dir}", file=sys.stderr)
            return 2

    trials = load_trials(
        results_dir,
        mode_filter=args.mode,
        series_dirs=explicit_dirs,
        interval_ms_filter=args.interval_ms,
        seconds_filter=args.seconds,
    )
    if not trials:
        print(f"No valid trial rows found for selection under {results_dir}", file=sys.stderr)
        return 1

    by_cohort: dict[CohortKey, list[TrialRecord]] = defaultdict(list)
    for tr in trials:
        by_cohort[tr.cohort].append(tr)

    if args.out is not None:
        out_root = args.out
    elif manifest_path is not None:
        base_plots = (
            manifest_path.parent.parent / "plots"
            if manifest_path.parent.name == "_matrix_manifests"
            else results_dir / "plots"
        )
        out_root = base_plots / manifest_path.stem
    else:
        out_root = results_dir / "plots"
    out_root.mkdir(parents=True, exist_ok=True)

    all_agg: list[AggStats] = []
    cohorts_meta: list[tuple[CohortKey, int, int, int]] = []

    for cohort in sorted(by_cohort.keys(), key=lambda c: (c.mode, c.nodes, c.seconds, c.slug())):
        c_trials = by_cohort[cohort]
        agg_rows, n_charts = generate_cohort_outputs(cohort, c_trials, out_root, args.step_ms)
        all_agg.extend(agg_rows)
        n_series = len({tr.series_dir.resolve() for tr in c_trials})
        cohorts_meta.append((cohort, n_series, len(c_trials), n_charts))
        print(
            f"[{cohort.slug()}] mode={cohort.mode} | series={n_series} | "
            f"trials={len(c_trials)} | charts={n_charts} -> {out_root / cohort.slug()}"
        )

    write_summary_csv(out_root / "summary_all_cohorts.csv", all_agg)
    write_root_index_html(out_root / "index.html", cohorts_meta)
    print(f"Done. Index: {out_root / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Batch runner for the UDP Lab 11-scenario experiment matrix.

Executes each scenario via:
    docker compose exec -T controller python lab.py run ...
(or locally via `python src/lab.py local ...` when `--mode local` is used).

Each scenario invocation writes its own unique series subdirectory under
`results/` (mounted as `/results` in the controller), and this script stores a
separate per-execution manifest under `results/_matrix_manifests/`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = Path(__file__).resolve().parent / "matrix_config.json"

ALL_ALGORITHMS = (
    "singlecast",
    "multicast",
    "broadcast",
    "push",
    "pull",
    "push_pull",
    "broadcast_pull",
)


def _format_num(value: int | float) -> str:
    if isinstance(value, bool):
        raise ValueError(f"Boolean is not a valid numeric parameter: {value!r}")
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite numeric value: {value!r}")
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def _positive_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val) or val <= 0:
        raise argparse.ArgumentTypeError(f"Expected finite positive number, got {raw!r}")
    return val


def _non_negative_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val) or val < 0:
        raise argparse.ArgumentTypeError(f"Expected finite non-negative number, got {raw!r}")
    return val


def _positive_int(raw: str) -> int:
    val = int(raw)
    if val <= 0:
        raise argparse.ArgumentTypeError(f"Expected positive integer, got {raw!r}")
    return val


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or "scenarios" not in data or "defaults" not in data:
        raise ValueError(f"Invalid matrix config structure in {path}")
    if not isinstance(data["scenarios"], list) or not data["scenarios"]:
        raise ValueError(f"No scenarios defined in {path}")
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the UDP Lab experiment matrix (11 scenarios, 7 algorithms, "
            "30 repeats with seeds 42-71 by default) via docker compose exec."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Path to matrix JSON config (default: {DEFAULT_CONFIG.relative_to(REPO_ROOT)})",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke mode: run quick subset of scenarios with shorter repeats/window from config.",
    )
    parser.add_argument(
        "--mode",
        choices=("docker", "local"),
        default="docker",
        help="Execution mode: 'docker' runs `docker compose exec -T controller python lab.py run`; "
        "'local' runs `<python> src/lab.py local` (emulated).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Run only specific scenario names from the config.",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=ALL_ALGORITHMS,
        default=None,
        help="Override algorithm list.",
    )
    parser.add_argument("--nodes", type=_positive_int, default=None, help="Total nodes N (source + receivers).")
    parser.add_argument("--repeat", type=_positive_int, default=None, help="Repeats per scenario (default: 30, seeds 42..71).")
    parser.add_argument("--seed", type=int, default=None, help="Starting seed (default: 42).")
    parser.add_argument("--seconds", type=_positive_float, default=None, help="Measurement window W in seconds.")
    parser.add_argument("--interval-ms", type=_positive_float, default=None, help="Gossip/pull tick interval in ms.")
    parser.add_argument("--fanout", type=_positive_int, default=None, help="Gossip fanout k.")
    parser.add_argument("--group-size", type=_positive_int, default=None, help="Multicast group size.")
    parser.add_argument("--delay-ms", type=_non_negative_float, default=None, help="Artificial incoming delay in ms.")
    parser.add_argument(
        "--groups",
        choices=("native", "emulated"),
        default=None,
        help="Group mode for docker `lab.py run` (ignored in --mode local, which is always emulated).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Host results directory mounted to /results in controller (default: ./results).",
    )
    parser.add_argument(
        "--service",
        default="controller",
        help="Docker Compose controller service name (default: controller).",
    )
    parser.add_argument(
        "--compose-file",
        type=Path,
        default=None,
        help="Optional explicit compose file path passed via `docker compose -f`.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands and exit without executing them.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue executing remaining scenarios if one invocation fails.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List scenarios from the config and exit.",
    )
    return parser


def snapshot_subdirs(results_dir: Path) -> set[str]:
    if not results_dir.exists():
        return set()
    return {
        p.name
        for p in results_dir.iterdir()
        if p.is_dir() and not p.name.startswith("_")
    }


def build_command(
    *,
    mode: str,
    scenario: dict[str, Any],
    params: dict[str, Any],
    service: str,
    compose_file: Path | None,
    results_dir: Path,
) -> list[str]:
    common_args = [
        "--nodes",
        str(params["nodes"]),
        "--algorithms",
        *params["algorithms"],
        "--loss",
        _format_num(scenario["loss"]),
        "--down",
        str(scenario["down"]),
        "--fanout",
        str(params["fanout"]),
        "--interval-ms",
        _format_num(params["interval_ms"]),
        "--group-size",
        str(params["group_size"]),
        "--delay-ms",
        _format_num(params["delay_ms"]),
        "--seconds",
        _format_num(params["seconds"]),
        "--repeat",
        str(params["repeat"]),
        "--seed",
        str(params["seed"]),
    ]

    if mode == "docker":
        cmd = ["docker", "compose"]
        if compose_file is not None:
            cmd.extend(["-f", str(compose_file)])
        cmd.extend(
            [
                "exec",
                "-T",
                service,
                "python",
                "lab.py",
                "run",
                "--groups",
                str(params["groups"]),
                *common_args,
            ]
        )
        return cmd

    return [
        sys.executable,
        str(REPO_ROOT / "src" / "lab.py"),
        "local",
        "--results",
        str(results_dir),
        *common_args,
    ]


def validate_params(params: dict[str, Any]) -> None:
    nodes = params["nodes"]
    if nodes < 2:
        raise ValueError(f"--nodes must be >= 2, got {nodes}")
    fanout = params["fanout"]
    if not (1 <= fanout <= nodes - 1):
        raise ValueError(f"--fanout must satisfy 1 <= k <= N-1 ({nodes - 1}), got {fanout}")
    if params["group_size"] < 1:
        raise ValueError(f"--group-size must be >= 1, got {params['group_size']}")
    if params["repeat"] < 1:
        raise ValueError(f"--repeat must be >= 1, got {params['repeat']}")
    if not math.isfinite(params["seconds"]) or params["seconds"] <= 0:
        raise ValueError(f"--seconds must be finite and > 0, got {params['seconds']}")
    if not math.isfinite(params["interval_ms"]) or params["interval_ms"] <= 0:
        raise ValueError(f"--interval-ms must be finite and > 0, got {params['interval_ms']}")
    if not math.isfinite(params["delay_ms"]) or params["delay_ms"] < 0:
        raise ValueError(f"--delay-ms must be finite and >= 0, got {params['delay_ms']}")
    if not params["algorithms"]:
        raise ValueError("At least one algorithm must be specified")
    if len(set(params["algorithms"])) != len(params["algorithms"]):
        raise ValueError("Duplicate algorithms in matrix")
    if any(name not in ALL_ALGORITHMS for name in params["algorithms"]):
        raise ValueError("Unknown algorithm in matrix")


def validate_scenarios(scenarios: list[dict[str, Any]], nodes: int) -> None:
    for sc in scenarios:
        name = sc.get("name", "<unnamed>")
        if "loss" not in sc or "down" not in sc:
            raise ValueError(f"Scenario {name!r} must define both 'loss' and 'down'")
        raw_loss = sc["loss"]
        if isinstance(raw_loss, bool) or not isinstance(raw_loss, (int, float)):
            raise ValueError(f"Scenario {name!r} has non-numeric loss={raw_loss!r}")
        loss = float(raw_loss)
        if not math.isfinite(loss) or not (0.0 <= loss <= 1.0):
            raise ValueError(f"Scenario {name!r} has invalid loss={raw_loss!r}; must be finite in [0, 1]")

        raw_down = sc["down"]
        if isinstance(raw_down, bool) or not isinstance(raw_down, int):
            raise ValueError(f"Scenario {name!r} has non-integer down={raw_down!r}")
        if not (0 <= raw_down <= nodes - 2):
            raise ValueError(
                f"Scenario {name!r} has invalid down={raw_down}; must satisfy 0 <= down <= nodes - 2 ({nodes - 2})"
            )


def format_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config_path = args.config if args.config.is_absolute() else (REPO_ROOT / args.config)
    config = load_config(config_path)

    defaults = dict(config["defaults"])
    quick_cfg = dict(config.get("quick", {}))

    if args.list:
        print(f"Matrix config: {config_path}")
        print(f"Total scenarios: {len(config['scenarios'])}")
        for idx, sc in enumerate(config["scenarios"], start=1):
            marker = " [quick]" if sc["name"] in quick_cfg.get("scenarios", []) else ""
            print(
                f"  {idx:2d}. {sc['name']:<18} loss={sc['loss']:<5} down={sc['down']:<3} "
                f"({sc.get('category', '')}){marker} - {sc.get('description', '')}"
            )
        return 0

    params: dict[str, Any] = {
        "nodes": int(defaults.get("nodes", 101)),
        "groups": str(defaults.get("groups", "native")),
        "algorithms": list(defaults.get("algorithms", ALL_ALGORITHMS)),
        "fanout": int(defaults.get("fanout", 3)),
        "interval_ms": float(defaults.get("interval_ms", 100)),
        "group_size": int(defaults.get("group_size", 10)),
        "delay_ms": float(defaults.get("delay_ms", 0)),
        "seconds": float(defaults.get("seconds", 3)),
        "repeat": int(defaults.get("repeat", 30)),
        "seed": int(defaults.get("seed", 42)),
    }

    if args.quick:
        if "repeat" in quick_cfg:
            params["repeat"] = int(quick_cfg["repeat"])
        if "seconds" in quick_cfg:
            params["seconds"] = float(quick_cfg["seconds"])
        if "interval_ms" in quick_cfg:
            params["interval_ms"] = float(quick_cfg["interval_ms"])

    if args.nodes is not None:
        params["nodes"] = args.nodes
    if args.groups is not None:
        params["groups"] = args.groups
    if args.algorithms is not None:
        params["algorithms"] = list(args.algorithms)
    if args.fanout is not None:
        params["fanout"] = args.fanout
    if args.interval_ms is not None:
        params["interval_ms"] = args.interval_ms
    if args.group_size is not None:
        params["group_size"] = args.group_size
    if args.delay_ms is not None:
        params["delay_ms"] = args.delay_ms
    if args.seconds is not None:
        params["seconds"] = args.seconds
    if args.repeat is not None:
        params["repeat"] = args.repeat
    if args.seed is not None:
        params["seed"] = args.seed

    if args.mode == "local":
        params["groups"] = "emulated"

    try:
        validate_params(params)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    all_scenarios: list[dict[str, Any]] = config["scenarios"]
    by_name = {sc["name"]: sc for sc in all_scenarios}
    if len(by_name) != len(all_scenarios):
        print("Error: scenario names must be unique", file=sys.stderr)
        return 2
    selection = args.scenarios
    if selection is None and args.quick:
        selection = quick_cfg.get("scenarios")
        if not selection:
            print("Error: quick mode requires a nonempty list of scenarios", file=sys.stderr)
            return 2
    if selection is not None:
        if len(set(selection)) != len(selection):
            print("Error: repeated scenario name in selection", file=sys.stderr)
            return 2
        unknown = [name for name in selection if name not in by_name]
        if unknown:
            print(
                f"Error: unknown scenario(s): {', '.join(unknown)}. "
                f"Available: {', '.join(by_name)}",
                file=sys.stderr,
            )
            return 2
        selected = [by_name[name] for name in selection]
    else:
        selected = list(all_scenarios)

    try:
        validate_scenarios(selected, params["nodes"])
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    results_dir = args.results_dir if args.results_dir.is_absolute() else (REPO_ROOT / args.results_dir)
    seed_end = params["seed"] + params["repeat"] - 1
    total_trials = len(selected) * len(params["algorithms"]) * params["repeat"]

    print(
        f"UDP Lab Matrix | mode={args.mode} ({params['groups']}) | "
        f"scenarios={len(selected)} | algorithms={len(params['algorithms'])} | "
        f"repeat={params['repeat']} (seeds {params['seed']}..{seed_end}) | "
        f"nodes={params['nodes']} | seconds={_format_num(params['seconds'])} | "
        f"interval_ms={_format_num(params['interval_ms'])} | planned_trials={total_trials}"
    )

    matrix_run_id = (
        f"matrix_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_"
        f"{params['groups']}_{uuid.uuid4().hex[:6]}"
    )

    manifest: dict[str, Any] = {
        "matrix_run_id": matrix_run_id,
        "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "config_path": str(config_path),
        "mode": args.mode,
        "quick": bool(args.quick),
        "dry_run": bool(args.dry_run),
        "params": params,
        "seed_range": [params["seed"], seed_end],
        "planned_scenarios": len(selected),
        "planned_trials": total_trials,
        "executions": [],
    }

    failures = 0
    executed_count = 0

    for index, sc in enumerate(selected, start=1):
        loss = float(sc["loss"])
        down = int(sc["down"])

        cmd = build_command(
            mode=args.mode,
            scenario=sc,
            params=params,
            service=args.service,
            compose_file=args.compose_file,
            results_dir=results_dir,
        )
        cmd_str = format_cmd(cmd)
        print(f"[{index}/{len(selected)}] {sc['name']} (loss={loss}, down={down})")
        print(f"  $ {cmd_str}")

        if args.dry_run:
            manifest["executions"].append(
                {
                    "scenario": sc["name"],
                    "loss": loss,
                    "down": down,
                    "status": "dry_run",
                    "command": cmd,
                }
            )
            executed_count += 1
            continue

        results_dir.mkdir(parents=True, exist_ok=True)
        before_dirs = snapshot_subdirs(results_dir)
        t0 = time.monotonic()
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        elapsed_s = round(time.monotonic() - t0, 3)
        after_dirs = snapshot_subdirs(results_dir)
        created_dirs = sorted(after_dirs - before_dirs)
        valid_dirs = [d for d in created_dirs if (results_dir / d / "runs.csv").is_file()]
        executed_count += 1

        if proc.stdout.strip():
            for line in proc.stdout.strip().splitlines()[-10:]:
                print(f"    {line}")
        if proc.returncode != 0 and proc.stderr.strip():
            for line in proc.stderr.strip().splitlines()[-10:]:
                print(f"    [stderr] {line}", file=sys.stderr)

        output_missing = proc.returncode == 0 and not valid_dirs
        succeeded = proc.returncode == 0 and bool(valid_dirs)
        error_detail = None
        if output_missing:
            error_detail = (
                f"Command exited 0, but no new series directory containing runs.csv "
                f"was written under host directory {results_dir}"
            )
        elif proc.returncode != 0:
            error_detail = f"Command exited with code {proc.returncode}"

        record = {
            "scenario": sc["name"],
            "category": sc.get("category", ""),
            "loss": loss,
            "down": down,
            "status": "ok" if succeeded else "failed",
            "returncode": proc.returncode,
            "error": error_detail,
            "elapsed_s": elapsed_s,
            "command": cmd,
            "result_dir_names": valid_dirs,
            "result_dirs": [str(results_dir / d) for d in valid_dirs],
            "created_dirs_without_runs": [d for d in created_dirs if d not in valid_dirs],
            "stdout_tail": proc.stdout.strip().splitlines()[-20:],
            "stderr_tail": proc.stderr.strip().splitlines()[-20:],
        }
        manifest["executions"].append(record)

        if succeeded:
            print(f"  OK in {elapsed_s:.2f}s -> {', '.join(valid_dirs)}")
        else:
            failures += 1
            print(
                f"  FAILED ({error_detail}) in {elapsed_s:.2f}s",
                file=sys.stderr,
            )
            if not args.continue_on_error:
                break

    manifest["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    manifest["executed_scenarios"] = executed_count
    manifest["failures"] = failures

    if not args.dry_run:
        manifests_dir = results_dir / "_matrix_manifests"
        manifests_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifests_dir / f"{matrix_run_id}.json"
        with manifest_path.open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)
        print(f"Manifest saved: {manifest_path}")

    if executed_count == 0:
        print("Error: no runnable scenarios for the given --nodes/options.", file=sys.stderr)
        return 2
    if failures > 0:
        print(f"Completed with {failures} failure(s).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

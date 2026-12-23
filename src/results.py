"""Incremental persistence of valid trials and separate technical logs."""

import csv
import json
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .config import RunConfig
from .curves import CURVE_FIELDS, curve_rows
from .metrics import RUN_FIELDS, SUMMARY_FIELDS, summarize_series
from .transport import Address


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SeriesFiles(ExitStack):
    def __init__(self, root: Path, config: RunConfig, lab_net: str, plan: list[dict], *, static_arp: bool = False) -> None:
        super().__init__()
        root.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.path = root.resolve() / f"series-{timestamp}-{uuid4().hex[:8]}"
        self.path.mkdir()
        self.config = config
        self.runs: list[dict] = []
        self.errors = 0
        self.diagnostic_count = 0
        self.metadata = {
            **asdict(config), "lab_net": lab_net, "static_arp": static_arp, "started_at_utc": utc_now(), "status": "running",
            "plan": plan, "participants": [], "address_books": [],
        }

    def __enter__(self) -> "SeriesFiles":
        with ExitStack() as pending:
            self.runs_file = pending.enter_context(self._open("runs.csv"))
            self.nodes_file = pending.enter_context(self._open("nodes.jsonl"))
            self.curves_file = pending.enter_context(self._open("curves.csv"))
            self.errors_file = pending.enter_context(self._open("errors.jsonl"))
            self.diagnostics_file = pending.enter_context(self._open("diagnostics.jsonl"))
            self.run_writer = csv.DictWriter(self.runs_file, RUN_FIELDS)
            self.curve_writer = csv.DictWriter(self.curves_file, CURVE_FIELDS)
            self.run_writer.writeheader()
            self.curve_writer.writeheader()
            self._write_config()
            self.enter_context(pending.pop_all())
        return self

    def _open(self, name: str):
        return (self.path / name).open("w", encoding="utf-8", newline="")

    def _write_config(self) -> None:
        temporary = self.path / "config.json.tmp"
        temporary.write_text(json.dumps(self.metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(self.path / "config.json")

    def address_book(self, addresses: tuple[Address, ...], macs: dict[str, str]) -> int:
        book = []
        for node_id, (ip, port) in enumerate(addresses):
            entry = {"node_id": node_id, "ip": ip, "udp_port": port}
            if ip in macs:
                entry["mac"] = macs[ip]
            book.append(entry)
        books = self.metadata["address_books"]
        if book not in books:
            books.append(book)
            if len(books) == 1:
                self.metadata["participants"] = book
            self._write_config()
        return books.index(book)

    def trial(self, run: dict, reports: list[dict]) -> None:
        self.nodes_file.writelines(json.dumps(report, allow_nan=False) + "\n" for report in reports)
        self.nodes_file.flush()
        self.curve_writer.writerows(curve_rows(run, reports, self.config.step_ms))
        self.curves_file.flush()
        self.run_writer.writerow(run)
        self.runs_file.flush()
        self.runs.append(run)

    def technical_error(self, **entry) -> None:
        self.errors += 1
        self._log(self.errors_file, entry)

    def diagnostic(self, **entry) -> None:
        self.diagnostic_count += 1
        self._log(self.diagnostics_file, entry)

    @staticmethod
    def _log(file, entry: dict) -> None:
        file.write(json.dumps({"at_utc": utc_now(), **entry}, allow_nan=False) + "\n")
        file.flush()

    def finish(self, status: str, failed_runs: int) -> None:
        with self._open("summary.csv") as summary:
            writer = csv.DictWriter(summary, SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(summarize_series(self.config, self.runs))
        self.metadata.update(
            status=status, finished_at_utc=utc_now(), valid_runs=len(self.runs),
            failed_runs=failed_runs, technical_errors=self.errors, diagnostics=self.diagnostic_count,
        )
        self._write_config()

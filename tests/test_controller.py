import asyncio
import csv
import json
import math
from pathlib import Path
import tempfile
import time
import unittest

from src.controller import Controller
from src.config import RunConfig
from tests.check_results import validate_series


async def _write_json(writer, message):
    writer.write(json.dumps(message).encode("utf-8") + b"\n")
    await writer.drain()


async def _read_json(reader):
    line = await reader.readline()
    if not line:
        raise EOFError("test peer connection closed")
    return json.loads(line)


async def _close_writer(writer):
    writer.close()
    await writer.wait_closed()


async def _wait_until(deadline):
    while (remaining := deadline - time.perf_counter()) > 0:
        await asyncio.sleep(remaining)


class ControllerIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.controller = Controller(Path(temporary.name), "172.30.64.0/22")
        self.node_port, self.cli_port = await self.controller.start("127.0.0.1", 0, 0, 0)
        self.metrics_port = self.controller.servers[2].sockets[0].getsockname()[1]
        self.addAsyncCleanup(self.controller.close)

    async def register(self, udp_port):
        reader, writer = await asyncio.open_connection("127.0.0.1", self.node_port)
        self.addAsyncCleanup(_close_writer, writer)
        await _write_json(writer, {"type": "register", "udp_port": udp_port})
        self.assertEqual(await asyncio.wait_for(_read_json(reader), 5), {"type": "registered"})
        return reader, writer

    async def request_run(self, **changes):
        config = {
            "nodes": 3, "fanout": 1, "down": 1, "groups": "emulated",
            "algorithms": ["singlecast"], "seconds": 0.1,
            "control_timeout": 0.45, "registration_timeout": 0.5, "retries": 1, **changes,
        }
        reader, writer = await asyncio.open_connection("127.0.0.1", self.cli_port)
        try:
            await _write_json(writer, {"type": "run", "config": config})
            return await asyncio.wait_for(_read_json(reader), 12)
        finally:
            await _close_writer(writer)

    async def scrape(self):
        reader, writer = await asyncio.open_connection("127.0.0.1", self.metrics_port)
        try:
            writer.write(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            await writer.drain()
            response = await asyncio.wait_for(reader.read(), 5)
        finally:
            await _close_writer(writer)
        status, body = response.split(b"\r\n\r\n", 1)
        self.assertTrue(status.startswith(b"HTTP/1.1 200 OK"), status)
        return {key: float(value) for key, value in (
            line.split() for line in body.decode("utf-8").splitlines() if not line.startswith("#")
        )}

    async def fake_node(self, reader, writer, preparations, prepare_started, skip_first_report=False):
        delayed_report = None
        prepared = None
        while True:
            command = await _read_json(reader)
            kind = command["type"]
            if kind == "abort":
                continue
            if kind == "prepare":
                prepared = command
                preparations.append(command)
                prepare_started.set()
                if delayed_report is not None:
                    await _write_json(writer, delayed_report)
                    delayed_report = None
                await _write_json(writer, {
                    "type": "ready", "trial_id": command["trial_id"], "node_id": command["node_id"],
                })
                continue
            self.assertEqual(kind, "start")
            self.assertEqual(command["trial_id"], prepared["trial_id"])
            start = command["start"]
            await _wait_until(start + 0.005)
            identity = {"trial_id": command["trial_id"], "node_id": prepared["node_id"]}
            await _write_json(writer, {"type": "started", **identity})
            await _wait_until(start + prepared["seconds"] + 0.005)
            source = prepared["node_id"] == 0
            down = prepared["down"]
            loss = prepared["loss"]
            sent = len(prepared["participants"]) - 1 if source else 0
            report = {
                "type": "report", **identity, "down": down,
                "first_ms": None if source or down or loss == 1 else 10,
                "sent": sent, "queries": 0, "bytes_sent": sent * 128, "duplicates": 0,
                "dropped": int(not source and not down and loss == 1), "socket_errors": 0,
            }
            if skip_first_report:
                # Inject the first attempt's report at the start of the retry.
                delayed_report = report
                skip_first_report = False
            else:
                await _write_json(writer, report)

    async def stop_node(self, task):
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def test_report_timeout_retries_the_same_seed_and_excludes_failed_attempt(self):
        prepare_started = asyncio.Event()
        preparations = {}
        for port in (19210, 19208, 19209):
            reader, writer = await self.register(port)
            preparations[port] = []
            task = asyncio.create_task(self.fake_node(
                reader, writer, preparations[port], prepare_started, skip_first_report=(port == 19210),
            ))
            self.addAsyncCleanup(self.stop_node, task)

        with self.assertLogs("src.controller", level="WARNING") as logs:
            async with asyncio.TaskGroup() as group:
                request = group.create_task(self.request_run())
                await asyncio.wait_for(prepare_started.wait(), 5)
                metrics = await self.scrape()
                self.assertEqual(metrics["lab_registered_nodes"], 3)
                self.assertEqual(metrics["lab_series_active"], 1)
                concurrent = await self.request_run()
                self.assertFalse(concurrent["ok"], concurrent)
                self.assertIn("already running", concurrent["error"])
        response = request.result()
        self.assertTrue(response["ok"], response)
        self.assertEqual(response["valid_runs"], 1)
        self.assertEqual(response["technical_errors"], 1)
        self.assertEqual(response["failed_runs"], 0)
        self.assertTrue(any("timeout waiting for report; missing node IDs [2]" in log
                            for log in logs.output), logs.output)

        directory = Path(response["directory"])
        checked = validate_series(directory)
        self.assertEqual(checked.issues, [])
        failed, = [json.loads(line) for line in (directory / "errors.jsonl").read_text(
            encoding="utf-8").splitlines()]
        self.assertEqual((failed["algorithm"], failed["seed"], failed["attempt"], failed["stage"]),
                         ("singlecast", 42, 1, "trial"))
        with (directory / "runs.csv").open(encoding="utf-8", newline="") as stream:
            valid, = csv.DictReader(stream)
        self.assertEqual((valid["seed"], valid["attempt"]), ("42", "2"))
        self.assertNotEqual(int(valid["trial_id"]), failed["trial_id"])
        self.assertEqual(checked.node_reports, 3)

        for index, port in enumerate((19208, 19209, 19210)):
            previous, retry = preparations[port]
            self.assertEqual((previous["seed"], retry["seed"]), (42, 42))
            self.assertEqual((previous["node_id"], retry["node_id"]), (index, index))
            self.assertEqual(previous["down"], retry["down"])
            self.assertEqual(previous["trial_id"], failed["trial_id"])
            self.assertEqual(retry["trial_id"], int(valid["trial_id"]))

        metrics = await self.scrape()
        self.assertEqual(metrics["lab_series_active"], 0)
        self.assertEqual(metrics['lab_coverage_pct{algorithm="singlecast"}'], 100)
        self.assertEqual(metrics['lab_t95_seconds{algorithm="singlecast"}'], 0.01)
        loss = await self.request_run(loss=1)
        self.assertTrue(loss["ok"], loss)
        self.assertEqual(validate_series(Path(loss["directory"])).issues, [])
        metrics = await self.scrape()
        self.assertEqual(metrics["lab_registered_nodes"], 3)
        self.assertEqual(metrics["lab_series_active"], 0)
        self.assertEqual(metrics['lab_coverage_pct{algorithm="singlecast"}'], 0)
        self.assertTrue(math.isnan(metrics['lab_t95_seconds{algorithm="singlecast"}']))
        self.assertEqual(metrics['lab_source_sent{algorithm="singlecast"}'], 2)
        self.assertEqual(metrics['lab_sent{algorithm="singlecast"}'], 2)
        self.assertEqual(metrics['lab_bytes_sent{algorithm="singlecast"}'], 256)
        self.assertEqual(metrics['lab_dropped{algorithm="singlecast"}'], 1)
        self.assertEqual(metrics['lab_socket_errors{algorithm="singlecast"}'], 0)
        self.assertTrue(all("trial_id" not in name for name in metrics))

    async def test_new_series_clears_previous_algorithm_metrics(self):
        for port in (19201, 19202, 19203):
            reader, writer = await self.register(port)
            task = asyncio.create_task(self.fake_node(reader, writer, [], asyncio.Event()))
            self.addAsyncCleanup(self.stop_node, task)
        first = await self.request_run(algorithms=["singlecast"])
        self.assertTrue(first["ok"], first)
        self.assertIn('lab_sent{algorithm="singlecast"}', await self.scrape())
        second = await self.request_run(algorithms=["broadcast"])
        self.assertTrue(second["ok"], second)
        samples = await self.scrape()
        self.assertIn('lab_sent{algorithm="broadcast"}', samples)
        self.assertFalse(any("singlecast" in key for key in samples))

    async def test_multicast_diagnostics_check_partial_group_and_ignore_down_node(self):
        config = RunConfig(nodes=6, group_size=2, down=1)
        addresses = tuple((f"172.30.64.{i+10}", 9000) for i in range(6))
        reports = [
            {"node_id": i, "down": i == 2, "first_ms": None if i in (0, 2, 5) else 5}
            for i in range(6)
        ]
        notes = self.controller._diagnostics(config, "multicast", addresses, reports, {"socket_errors": 0})
        self.assertEqual(len(notes), 1)
        self.assertIn("239.192.0.3", notes[0])
        self.assertIn("[5]", notes[0])

    async def test_registration_timeout_records_expected_and_actual_count(self):
        await self.register(19208)
        with self.assertLogs("src.controller", level="WARNING"):
            response = await self.request_run(registration_timeout=0.1)
        self.assertFalse(response["ok"], response)
        self.assertIn("expected 3 nodes, registered 1", response["error"])
        directory = Path(response["directory"])
        entry, = [json.loads(line) for line in (directory / "errors.jsonl").read_text(
            encoding="utf-8").splitlines()]
        self.assertEqual(entry["stage"], "registration")
        self.assertIn("expected 3 nodes, registered 1", entry["detail"])
        self.assertEqual(response["valid_runs"], 0)
        self.assertEqual(response["technical_errors"], 1)
        self.assertEqual((directory / "nodes.jsonl").read_bytes(), b"")
        with (directory / "summary.csv").open(encoding="utf-8", newline="") as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(row["valid_runs"], "0")
        self.assertEqual(row["t95_success_rate"], "")

    async def test_tcp_disconnect_during_start_is_logged_and_excluded(self):
        source = await self.register(19208)
        receiver = await self.register(19209)

        async def ready(node, disconnect):
            reader, writer = node
            prepare = await _read_json(reader)
            self.assertEqual(prepare["type"], "prepare")
            await _write_json(writer, {
                "type": "ready", "trial_id": prepare["trial_id"], "node_id": prepare["node_id"],
            })
            start = await _read_json(reader)
            self.assertEqual(start["type"], "start")
            if disconnect:
                await _close_writer(writer)

        with self.assertLogs("src.controller", level="WARNING"):
            async with asyncio.TaskGroup() as group:
                request = group.create_task(self.request_run(nodes=2, down=0, retries=0))
                group.create_task(ready(source, False))
                group.create_task(ready(receiver, True))
        response = request.result()
        self.assertFalse(response["ok"], response)
        self.assertEqual(response["failed_runs"], 1)
        self.assertEqual(response["valid_runs"], 0)
        directory = Path(response["directory"])
        entry = json.loads((directory / "errors.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(entry["stage"], "trial")
        self.assertIn("node 1 at", entry["detail"])
        self.assertIn("TCP control connection failed", entry["detail"])
        self.assertEqual((directory / "nodes.jsonl").read_bytes(), b"")

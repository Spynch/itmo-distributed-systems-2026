"""Registration, synchronized trials and monitoring for the UDP lab."""

import asyncio
import ipaddress
import logging
import socket
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from secrets import randbits

from .algorithms import STRATEGIES, multicast_groups
from .config import RunConfig
from .control import ControlError, STREAM_LIMIT, message_bytes, read_message, write_message
from .faults import algorithm_order, disabled_nodes
from .metrics import prometheus_text, summarize_trial, validate_report
from .neighbors import normalize_mac
from .results import SeriesFiles
from .transport import Address, UDP_PORT

LOG = logging.getLogger(__name__)
START_LEAD = 0.2
PHASES = ("ready", "started", "report")


@dataclass(eq=False, slots=True)
class Peer:
    address: Address
    writer: asyncio.StreamWriter
    mac: str | None = None
    attempt: "Attempt | None" = None


class Attempt:
    def __init__(self, trial_id: int, peers: tuple[Peer, ...], seconds: float) -> None:
        self.trial_id = trial_id
        self.ids = {peer: node_id for node_id, peer in enumerate(peers)}
        self.next_phase = [0] * len(peers)
        self.replies: dict[str, dict[int, dict]] = {phase: {} for phase in PHASES}
        self.changed = asyncio.Event()
        self.failure: str | None = None
        self.start: float | None = None
        self.seconds = seconds
        for peer in peers:
            peer.attempt = self

    def fail(self, peer: Peer, detail: str) -> None:
        if self.failure is None:
            self.failure = f"node {self.ids[peer]} at {peer.address}: {detail}"
        self.changed.set()

    def check(self) -> None:
        if self.failure is not None:
            raise ControlError(self.failure)

    def accept(self, peer: Peer, message: dict) -> None:
        if message.get("trial_id") != self.trial_id or type(message["trial_id"]) is not int:
            return  # A late reply can belong to a timed-out attempt.
        node_id = self.ids[peer]
        kind = message.get("type")
        if type(message.get("node_id")) is not int or message["node_id"] != node_id:
            self.fail(peer, f"unexpected node ID in {kind!r}")
            return
        if kind == "error":
            self.fail(peer, str(message.get("detail", "unspecified node error")))
            return
        phase = self.next_phase[node_id]
        if phase == len(PHASES) or kind != PHASES[phase]:
            self.fail(peer, f"out-of-order or duplicate reply {kind!r}")
            return
        if kind != "ready":
            now = time.perf_counter()
            if self.start is None or now < self.start:
                self.fail(peer, f"{kind} received before start")
                return
            if kind == "report" and now < self.start + self.seconds:
                self.fail(peer, "report received before the measurement window closed")
                return
        self.replies[kind][node_id] = message
        self.next_phase[node_id] += 1
        self.changed.set()

    async def collect(self, phase: str, timeout: float) -> dict[int, dict]:
        replies = self.replies[phase]
        try:
            async with asyncio.timeout(timeout):
                while True:
                    self.check()
                    if len(replies) == len(self.ids):
                        return replies
                    self.changed.clear()
                    await self.changed.wait()
        except TimeoutError as exc:
            missing = sorted(set(self.ids.values()) - replies.keys())
            raise ControlError(f"timeout waiting for {phase}; missing node IDs {missing}") from exc

    async def drain(self, timeout: float) -> None:
        try:
            async with asyncio.timeout(timeout):
                errors = await asyncio.gather(*(peer.writer.drain() for peer in self.ids), return_exceptions=True)
        except TimeoutError as exc:
            raise ControlError("timeout writing a command to nodes") from exc
        for peer, error in zip(self.ids, errors):
            if error is not None:
                self.fail(peer, f"could not write a TCP command: {error}")
        self.check()

    def close(self, completed: bool) -> None:
        abort = message_bytes({"type": "abort", "trial_id": self.trial_id})
        for peer in self.ids:
            peer.attempt = None
            if not completed and not peer.writer.is_closing():
                with suppress(OSError):
                    peer.writer.write(abort)


class Controller:
    def __init__(self, results: Path, lab_net: str, *, static_arp: bool = False) -> None:
        self.results = results
        self.network = ipaddress.IPv4Network(lab_net)
        self.static_arp = static_arp
        self.peers: dict[Address, Peer] = {}
        self.registrations_changed = asyncio.Event()
        self.series_active = False
        self.latest: dict[str, dict] = {}
        self.servers: list[asyncio.Server] = []
        self.writers: set[asyncio.StreamWriter] = set()
        self.trial_id = randbits(62)

    async def start(self, node_host: str, node_port: int, cli_port: int, metrics_port: int | None) -> tuple[int, int]:
        try:
            nodes = await self._listen(self._register, node_host, node_port)
            cli = await self._listen(self._accept_cli, "127.0.0.1", cli_port)
            if metrics_port is not None:
                await self._listen(self._metrics, node_host, metrics_port)
        except BaseException:
            await self.close()
            raise
        return nodes, cli

    async def _listen(self, handler, host: str, port: int) -> int:
        async def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            self.writers.add(writer)
            try:
                await handler(reader, writer)
            finally:
                writer.close()
                try:
                    with suppress(OSError):
                        await writer.wait_closed()
                finally:
                    self.writers.discard(writer)

        server = await asyncio.start_server(accept, host, port, family=socket.AF_INET, limit=STREAM_LIMIT)
        self.servers.append(server)
        return server.sockets[0].getsockname()[1]

    async def close(self) -> None:
        for server in self.servers:
            server.close()
        for writer in self.writers:
            writer.transport.abort()
        for server in self.servers:
            await server.wait_closed()
        self.servers.clear()

    async def _register(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        peer = None
        try:
            async with asyncio.timeout(5):
                message = await read_message(reader)
                port = message.get("udp_port")
                if message.get("type") != "register" or type(port) is not int or not 1 <= port <= 65535:
                    raise ControlError("expected registration with a valid UDP port")
                address = writer.get_extra_info("peername")[0], port
                if address in self.peers:
                    raise ControlError(f"duplicate registration at {address}")
                mac = None
                if "mac" in message:
                    try:
                        mac = normalize_mac(message["mac"])
                    except ValueError as exc:
                        raise ControlError(f"invalid MAC address from {address}: {exc}") from exc
                writer.write(message_bytes({"type": "registered"}))
                peer = Peer(address, writer, mac)
                self.peers[address] = peer
                self.registrations_changed.set()
                await writer.drain()
            while True:
                reply = await read_message(reader)
                if peer.attempt is not None:
                    peer.attempt.accept(peer, reply)
        except (ControlError, OSError, EOFError) as exc:
            if peer is not None and peer.attempt is not None:
                peer.attempt.fail(peer, f"TCP control connection failed: {exc}")
            if peer is None and isinstance(exc, ControlError):
                with suppress(OSError):
                    await write_message(writer, {"type": "error", "detail": str(exc)})
        finally:
            if peer is not None:
                del self.peers[peer.address]
                self.registrations_changed.set()

    async def _participants(self, expected: int, timeout: float) -> tuple[Peer, ...]:
        try:
            async with asyncio.timeout(timeout):
                while len(self.peers) != expected:
                    self.registrations_changed.clear()
                    await self.registrations_changed.wait()
        except TimeoutError as exc:
            raise ControlError(f"registration timed out: expected {expected} nodes, registered {len(self.peers)}") from exc
        return tuple(sorted(self.peers.values(), key=lambda peer: (ipaddress.IPv4Address(peer.address[0]), peer.address[1])))

    async def _accept_cli(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            async with asyncio.timeout(5):
                request = await read_message(reader)
            if request.get("type") != "run":
                raise ControlError("expected a run request")
            config = RunConfig.from_message(request.get("config"))
            if self.series_active:
                raise ControlError("another series is already running")
            self.series_active = True
            # A new series may use different failures, participants or strategies.
            self.latest.clear()
            try:
                result = await self._series(config)
            finally:
                self.series_active = False
        except (ControlError, ValueError, OSError, EOFError, OverflowError) as exc:
            result = {"ok": False, "error": str(exc)}
        with suppress(OSError):
            await write_message(writer, {"type": "result", **result})

    async def _series(self, config: RunConfig) -> dict:
        plan = []
        for seed in range(config.seed, config.seed + config.repeat):
            plan.append({
                "seed": seed, "algorithms": algorithm_order(config.algorithms, seed),
                "down_ids": disabled_nodes(config.nodes, config.down, seed),
            })
        failed_runs = 0
        error = None
        status = "interrupted"
        with SeriesFiles(self.results, config, str(self.network), plan, static_arp=self.static_arp) as files:
            try:
                try:
                    initial = await self._participants(config.nodes, config.registration_timeout)
                except ControlError as exc:
                    error = str(exc)
                    files.technical_error(stage="registration", detail=error)
                    LOG.warning("%s", error)
                    status = "failed"
                else:
                    files.address_book(tuple(peer.address for peer in initial), self._mac_book(initial))
                    for repetition in plan:
                        for algorithm in repetition["algorithms"]:
                            if not await self._repeat_trial(files, config, algorithm, repetition):
                                failed_runs += 1
                    if failed_runs:
                        error = f"{failed_runs} planned trials failed after retries. Details are in errors.jsonl"
                    status = "failed" if failed_runs else "completed"
            finally:
                files.finish(status, failed_runs)
        return {
            "ok": error is None, "directory": str(files.path), "valid_runs": len(files.runs),
            "failed_runs": failed_runs, "technical_errors": files.errors, "diagnostics": files.diagnostic_count,
            "error": error,
        }

    async def _repeat_trial(self, files: SeriesFiles, config: RunConfig, algorithm: str, repetition: dict) -> bool:
        seed = repetition["seed"]
        down = set(repetition["down_ids"])
        for attempt in range(1, config.retries + 2):
            self.trial_id += 1
            trial_id = self.trial_id
            context = {"trial_id": trial_id, "algorithm": algorithm, "seed": seed, "attempt": attempt}
            stage = "registration"
            try:
                peers = await self._participants(config.nodes, config.registration_timeout)
                addresses = tuple(peer.address for peer in peers)
                macs = self._mac_book(peers)
                address_book = files.address_book(addresses, macs)
                context["address_book"] = address_book
                stage = "trial"
                reports = await self._trial(config, algorithm, seed, trial_id, down, peers, addresses, macs)
            except (ControlError, OSError) as exc:
                files.technical_error(**context, stage=stage, detail=str(exc))
                LOG.warning("Trial %s %s seed %s attempt %s: %s", trial_id, algorithm, seed, attempt, exc)
                continue
            run = summarize_trial(config, algorithm, seed, trial_id, attempt, address_book, reports)
            files.trial(run, reports)
            self.latest[algorithm] = run
            for detail in self._diagnostics(config, algorithm, addresses, reports, run):
                files.diagnostic(**context, detail=detail)
                LOG.warning("Trial %s %s: %s", trial_id, algorithm, detail)
            return True
        return False

    def _mac_book(self, peers: tuple[Peer, ...]) -> dict[str, str]:
        return {peer.address[0]: peer.mac for peer in peers if peer.mac is not None}

    async def _trial(
        self, config: RunConfig, algorithm: str, seed: int, trial_id: int, down: set[int],
        peers: tuple[Peer, ...], addresses: tuple[Address, ...], macs: dict[str, str],
    ) -> list[dict]:
        native = config.groups == "native"
        if native and any(port != UDP_PORT for _, port in addresses):
            raise ControlError(f"native mode requires UDP port {UDP_PORT} on every node")
        if native or self.static_arp:
            if any(ipaddress.IPv4Address(ip) not in self.network for ip, _ in addresses):
                raise ControlError(f"bridge participants must have IPs inside LAB_NET ({self.network})")
        if self.static_arp:
            if len(macs) != len(peers) or len(set(macs.values())) != len(peers):
                raise ControlError("static ARP requires each node to register a unique IP and MAC with LAB_STATIC_ARP enabled")
        command = {
            "type": "prepare", "trial_id": trial_id, "algorithm": algorithm, "seed": seed,
            "participants": addresses, "groups": config.groups, "group_size": config.group_size,
            "lab_net": str(self.network), "loss": config.loss, "delay_ms": config.delay_ms,
            "fanout": config.fanout, "interval_ms": config.interval_ms, "seconds": config.seconds,
        }
        if self.static_arp:
            command["macs"] = macs
        exchange = Attempt(trial_id, peers, config.seconds)
        completed = False
        try:
            for node_id, peer in enumerate(peers):
                peer.writer.write(message_bytes({**command, "node_id": node_id, "down": node_id in down}))
            await exchange.drain(config.control_timeout)
            await exchange.collect("ready", config.control_timeout)

            start = time.perf_counter() + START_LEAD
            exchange.start = start
            start_bytes = message_bytes({"type": "start", "trial_id": trial_id, "start": start})
            for peer in peers:
                peer.writer.write(start_bytes)
            await exchange.drain(config.control_timeout)
            await exchange.collect("started", START_LEAD + config.control_timeout)
            remaining = max(0.0, start + config.seconds - time.perf_counter())
            replies = await exchange.collect("report", remaining + config.control_timeout)

            reports = []
            for node_id, peer in enumerate(peers):
                try:
                    reports.append(validate_report(replies[node_id], trial_id, node_id, node_id in down, config.seconds))
                except ValueError as exc:
                    raise ControlError(f"invalid report for node {node_id} at {peer.address}: {exc}") from exc
            completed = True
            return reports
        finally:
            exchange.close(completed)

    def _diagnostics(
        self, config: RunConfig, algorithm: str, addresses: tuple[Address, ...], reports: list[dict], run: dict,
    ) -> list[str]:
        strategy = STRATEGIES[algorithm]
        if config.groups != "native" or strategy.group_kind is None:
            return []
        notes = []
        if run["socket_errors"]:
            notes.append(f"native {strategy.group_kind} trial recorded {run['socket_errors']} UDP socket errors")
        if config.loss or config.delay_ms >= config.seconds * 1000:
            return notes
        if strategy.group_kind == "multicast":
            groups = multicast_groups(addresses[1:], config.group_size)
            for index, group in enumerate(groups):
                first = 1 + index * config.group_size
                missing = [report["node_id"] for report in reports[first:first + len(group.members)]
                           if not report["down"] and report["first_ms"] is None]
                if missing:
                    notes.append(f"IPv4 multicast {group.ip} did not reach available node IDs {missing} within the window")
        elif not strategy.group_fallback and run["delivered"] < run["available"]:
            notes.append(f"directed broadcast to {self.network.broadcast_address} reached {run['delivered']} of {run['available']} receivers")
        elif strategy.group_fallback and config.delay_ms < config.interval_ms:
            if not any(report["first_ms"] is not None and report["first_ms"] < config.interval_ms for report in reports):
                notes.append(f"no deliveries from broadcast to {self.network.broadcast_address} before the first Pull tick")
        return notes

    async def _metrics(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            async with asyncio.timeout(5):
                request = await reader.readuntil(b"\r\n\r\n")
            method, path, _ = request.split(b"\r\n", 1)[0].split()
            if method in (b"GET", b"HEAD") and path.split(b"?", 1)[0] == b"/metrics":
                status = b"200 OK"
                body = prometheus_text(len(self.peers), self.series_active, self.latest).encode("utf-8")
            else:
                status, body = b"404 Not Found", b"not found\n"
            header = (
                b"HTTP/1.1 " + status + b"\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
            )
            writer.write(header if method == b"HEAD" else header + body)
            await writer.drain()
        except (OSError, EOFError, ValueError, asyncio.LimitOverrunError):
            return

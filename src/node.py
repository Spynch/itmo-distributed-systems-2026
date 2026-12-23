"""A participant with a persistent TCP control connection and its own UDP socket."""

import asyncio
import ipaddress
import logging
import math
import random
import socket
import time
from contextlib import suppress
from dataclasses import asdict, dataclass, field

from .algorithms import STRATEGIES, Action, Group, State, Strategy, multicast_groups
from .control import ControlError, STREAM_LIMIT, read_message, write_message
from .faults import loss_rng, neighbor_rng
from .metrics import Counters
from .neighbors import StaticNeighbors, normalize_mac
from .transport import Address, DATA, QUERY, UDPWire, decode_packet, encode_packet, open_udp

LOG = logging.getLogger(__name__)


async def sleep_until(deadline: float) -> None:
    while (remaining := deadline - time.perf_counter()) > 0:
        await asyncio.sleep(remaining)


@dataclass(slots=True)
class Trial:
    trial_id: int
    state: State
    strategy: Strategy
    down: bool
    groups_mode: str
    allowed_senders: frozenset[Address]
    loss: float
    losses: random.Random
    delay: float
    duration: float
    interval: float
    payloads: dict[bytes, bytes]
    membership: tuple[str, str] | None = None
    start: float | None = None
    end: float = 0.0
    first_ms: float | None = None
    counters: Counters = field(default_factory=Counters)
    pending: set[asyncio.TimerHandle] = field(default_factory=set)

    def in_window(self, now: float) -> bool:
        return self.start is not None and self.start <= now < self.end


class Node:
    def __init__(
        self, host: str, port: int, udp_port: int, bind_ip: str = "0.0.0.0", *, static_arp: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self.udp_port = udp_port
        self.bind_ip = bind_ip
        self.static_arp = static_arp
        self.neighbors: StaticNeighbors | None = None
        self.wire: UDPWire
        self.trial: Trial | None = None
        self.trial_task: asyncio.Task | None = None

    async def run(self) -> None:
        if self.static_arp:
            self.neighbors = StaticNeighbors()
        self.wire = await open_udp(self.bind_ip, self.udp_port, self._receive, self._socket_error)
        try:
            while True:
                try:
                    await self._connect()
                except (OSError, EOFError, ControlError) as exc:
                    LOG.warning("Control connection %s:%s: %s", self.host, self.port, exc)
                    await asyncio.sleep(1)
        finally:
            self.wire.transport.close()

    async def _connect(self) -> None:
        async with asyncio.timeout(5):
            reader, writer = await asyncio.open_connection(
                self.host, self.port, family=socket.AF_INET, limit=STREAM_LIMIT,
            )
        try:
            address = (writer.get_extra_info("sockname")[0], self.wire.sock.getsockname()[1])
            registration = {"type": "register", "udp_port": address[1]}
            if self.neighbors is not None:
                registration["mac"] = self.neighbors.mac
            async with asyncio.timeout(5):
                await write_message(writer, registration)
                response = await read_message(reader)
            if response.get("type") != "registered":
                raise ControlError(response.get("detail", "registration rejected"))
            while True:
                await self._command(await read_message(reader), address, writer)
        finally:
            try:
                await self._reset()
            finally:
                writer.close()
                with suppress(OSError):
                    await writer.wait_closed()

    async def _command(self, command: dict, address: Address, writer: asyncio.StreamWriter) -> None:
        kind = command.get("type")
        trial_id = command.get("trial_id")
        if kind == "prepare":
            node_id = command.get("node_id")
            try:
                await self._reset()
                self.trial = self._prepare(command, address)
            except (KeyError, TypeError, ValueError, OSError, ControlError) as exc:
                await self._report_error(writer, trial_id, node_id, f"prepare: {exc}")
                return
            await write_message(writer, {"type": "ready", "trial_id": trial_id, "node_id": node_id})
        elif kind == "start":
            trial = self.trial
            if trial is None or trial.trial_id != trial_id:
                return
            start = command.get("start")
            if (trial.start is not None or type(start) not in (int, float)
                    or not math.isfinite(start) or time.perf_counter() >= start):
                await self._reset()
                await self._report_error(writer, trial_id, trial.state.node_id, "missed or invalid start")
                return
            trial.start = start
            trial.end = start + trial.duration
            self.trial_task = asyncio.create_task(self._measure(trial, writer))
        elif kind == "abort":
            if self.trial is not None and self.trial.trial_id == trial_id:
                await self._reset()
        else:
            raise ControlError(f"unknown controller message: {kind!r}")

    def _prepare(self, command: dict, address: Address) -> Trial:
        participants = tuple((ip, port) for ip, port in command["participants"])
        node_id = command["node_id"]
        if not 0 <= node_id < len(participants) or participants[node_id] != address:
            raise ControlError(f"address {address} does not match assigned node ID {node_id}")
        if self.neighbors is not None:
            self._prepare_neighbors(command, address[0], participants)
        elif "macs" in command:
            raise ControlError("controller enabled static ARP but LAB_STATIC_ARP is disabled on this node")
        trial_id = command["trial_id"]
        algorithm = STRATEGIES[command["algorithm"]]()
        group_mode = command["groups"]
        receivers = participants[1:]
        neighbors = participants[:node_id] + participants[node_id + 1:]
        state = State(node_id, node_id == 0, receivers, neighbors, command["fanout"],
                      neighbor_rng(command["seed"], node_id))

        if algorithm.group_kind == "multicast":
            state.groups = multicast_groups(receivers, command["group_size"])
        elif algorithm.group_kind == "broadcast":
            broadcast = ipaddress.IPv4Network(command["lab_net"]).broadcast_address
            state.groups = (Group(str(broadcast), receivers),)

        trial = Trial(
            trial_id, state, algorithm, command["down"], group_mode, frozenset(neighbors),
            command["loss"], loss_rng(command["seed"], node_id), command["delay_ms"] / 1000,
            command["seconds"], command["interval_ms"] / 1000,
            {kind: encode_packet(trial_id, kind) for kind in (DATA, QUERY)},
        )
        if group_mode == "native" and algorithm.group_kind == "multicast":
            local_ip = address[0]
            if state.is_source:
                self.wire.multicast_interface(local_ip)
            else:
                group = state.groups[(node_id - 1) // command["group_size"]].ip
                try:
                    self.wire.join_group(group, local_ip)
                except OSError as exc:
                    raise ControlError(f"cannot join IPv4 multicast group {group} on {local_ip}: {exc}") from exc
                trial.membership = (group, local_ip)
        return trial

    def _prepare_neighbors(self, command: dict, own_ip: str, participants: tuple[Address, ...]) -> None:
        assert self.neighbors is not None
        macs = command.get("macs")
        network = ipaddress.IPv4Network(command["lab_net"])
        ips = {ip for ip, _ in participants}
        if not isinstance(macs, dict) or macs.keys() != ips or macs[own_ip] != self.neighbors.mac:
            raise ControlError("missing or inconsistent MAC address book from controller")
        if len(ips) != len(participants) or any(ipaddress.IPv4Address(ip) not in network for ip in ips):
            raise ControlError(f"static ARP requires one address per node inside LAB_NET ({network})")
        self.neighbors.update({ip: normalize_mac(mac) for ip, mac in macs.items() if ip != own_ip})

    async def _measure(self, trial: Trial, writer: asyncio.StreamWriter) -> None:
        try:
            start = trial.start
            assert start is not None
            await sleep_until(start)
            if not trial.in_window(time.perf_counter()):
                raise ControlError("missed the entire measurement window")
            await write_message(writer, {
                "type": "started", "trial_id": trial.trial_id, "node_id": trial.state.node_id,
            }, drain=False)
            if not trial.down:
                await self._run_strategy(trial, start)
            await sleep_until(trial.end)
            self._release(trial)
            await write_message(writer, {
                "type": "report", "trial_id": trial.trial_id, "node_id": trial.state.node_id,
                "down": trial.down, "first_ms": trial.first_ms, **asdict(trial.counters),
            })
        except ControlError as exc:
            self._release(trial)
            try:
                await self._report_error(writer, trial.trial_id, trial.state.node_id, str(exc))
            except OSError:
                writer.close()
        except OSError:
            writer.close()

    async def _run_strategy(self, trial: Trial, start: float) -> None:
        self._send(trial, trial.strategy.on_start(trial.state))
        interval = max(trial.interval, math.ulp(start))
        tick = 1
        next_tick = start + interval
        while tick * interval < trial.duration and next_tick < trial.end:
            await sleep_until(next_tick)
            if not trial.in_window(time.perf_counter()):
                break
            self._send(trial, trial.strategy.on_tick(trial.state))
            now = time.perf_counter()
            # Keep the cadence anchored to the shared start and skip overdue ticks.
            tick = max(tick + 1, 1 + int((now - start) / interval))
            next_tick = max(start + tick * interval, math.nextafter(now, math.inf))

    def _receive(self, data: bytes, sender: Address) -> None:
        trial = self.trial
        if (trial is None or trial.down or not trial.in_window(time.perf_counter())
                or sender not in trial.allowed_senders):
            return
        packet = decode_packet(data)
        if packet is None or packet.trial_id != trial.trial_id:
            return
        if trial.losses.random() < trial.loss:
            trial.counters.dropped += 1
            return
        if not trial.delay:
            self._process(trial, packet.kind, sender)
            return

        loop = asyncio.get_running_loop()
        due = time.perf_counter() + trial.delay

        def delayed() -> None:
            nonlocal handle
            trial.pending.discard(handle)
            if trial is not self.trial:
                return
            remaining = due - time.perf_counter()
            if remaining > 0:
                handle = loop.call_later(remaining, delayed)
                trial.pending.add(handle)
                return
            self._process(trial, packet.kind, sender)

        handle = loop.call_later(trial.delay, delayed)
        trial.pending.add(handle)

    def _process(self, trial: Trial, kind: bytes, sender: Address) -> None:
        now = time.perf_counter()
        if trial is not self.trial or not trial.in_window(now):
            return
        if kind == DATA:
            if trial.state.informed:
                trial.counters.duplicates += 1
            else:
                trial.state.informed = True
                assert trial.start is not None
                elapsed_ms = (now - trial.start) * 1000
                trial.first_ms = min(elapsed_ms, math.nextafter(trial.duration * 1000, -math.inf))
        self._send(trial, trial.strategy.on_message(trial.state, kind, sender))

    def _send(self, trial: Trial, actions: list[Action]) -> None:
        for action in actions:
            target = action.target
            if isinstance(target, Group):
                endpoints = target.members if trial.groups_mode == "emulated" else ((target.ip, target.members[0][1]),)
            else:
                endpoints = (target,)
            payload = trial.payloads[action.kind]
            for endpoint in endpoints:
                if not trial.in_window(time.perf_counter()):
                    return
                trial.counters.sent += 1
                trial.counters.queries += action.kind == QUERY
                trial.counters.bytes_sent += len(payload)
                try:
                    self.wire.transport.sendto(payload, endpoint)
                except OSError as exc:
                    self._socket_error(exc)

    def _socket_error(self, exc: Exception) -> None:
        trial = self.trial
        if trial is not None and trial.in_window(time.perf_counter()):
            trial.counters.socket_errors += 1
            if trial.counters.socket_errors == 1:
                LOG.warning("Trial %s node %s UDP error: %s", trial.trial_id, trial.state.node_id, exc)

    @staticmethod
    async def _report_error(writer: asyncio.StreamWriter, trial_id: int, node_id: int, detail: str) -> None:
        await write_message(writer, {"type": "error", "trial_id": trial_id, "node_id": node_id, "detail": detail})

    def _release(self, trial: Trial) -> None:
        if self.trial is not trial:
            return
        self.trial = None
        for handle in trial.pending:
            handle.cancel()
        trial.pending.clear()
        if trial.membership is not None:
            try:
                self.wire.leave_group(*trial.membership)
            except OSError as exc:
                raise ControlError(f"cannot leave IPv4 multicast group {trial.membership[0]}: {exc}") from exc

    async def _reset(self) -> None:
        if self.trial_task is not None:
            self.trial_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.trial_task
            self.trial_task = None
        if self.trial is not None:
            self._release(self.trial)

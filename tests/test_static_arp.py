import asyncio
import errno
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from src.config import RunConfig
from src.control import ControlError
from src.controller import Controller, Peer
from src.lab import static_arp_enabled
from src.neighbors import StaticNeighbors, normalize_mac
from src.node import Node
from src.results import SeriesFiles


NETWORK = "172.30.64.0/22"
IPS = ("172.30.64.4", "172.30.64.6", "172.30.66.9")
MACS = ("02:10:20:30:40:ab", "00:10:20:30:40:bc", "0a:10:20:30:40:cd")
ADDRESSES = tuple((ip, 9000) for ip in IPS)
SET_ARP = 0x8955
DELETE_ARP = 0x8953
PERMANENT_COMPLETE = 0x06


def _wire_writer():
    return Mock(drain=AsyncMock(), wait_closed=AsyncMock())


def _written_messages(writer):
    return [json.loads(entry.args[0]) for entry in writer.write.call_args_list]


class StaticNeighborKernelTests(unittest.TestCase):
    def setUp(self):
        self.eth_address = Mock()
        self.eth_address.read_text.return_value = MACS[0].upper() + "\n"
        self.path = self.enterContext(patch("src.neighbors.Path", return_value=self.eth_address))
        platform = SimpleNamespace(platform="linux")
        self.enterContext(patch("src.neighbors.sys", platform))
        self.control = object()
        self.control_context = MagicMock()
        self.control_context.__enter__.return_value = self.control
        self.open_socket = Mock(return_value=self.control_context)
        fake_socket = SimpleNamespace(
            AF_INET=socket.AF_INET, SOCK_DGRAM=socket.SOCK_DGRAM,
            socket=self.open_socket, inet_aton=socket.inet_aton,
        )
        self.enterContext(patch("src.neighbors.socket", fake_socket))
        self.ioctl = Mock()
        self.enterContext(patch.dict(sys.modules, {"fcntl": SimpleNamespace(ioctl=self.ioctl)}))

    def requests(self):
        records = []
        for entry in self.ioctl.call_args_list:
            handle, operation, data = entry.args
            self.assertIs(handle, self.control)
            self.assertEqual(len(data), 68)
            self.assertEqual(int.from_bytes(data[:2], sys.byteorder), socket.AF_INET)
            self.assertEqual(data[2:4], bytes(2))
            self.assertEqual(int.from_bytes(data[16:18], sys.byteorder), 1)
            self.assertEqual(data[36:52], bytes(16))
            self.assertEqual(data[52:], b"eth0" + bytes(12))
            ip = socket.inet_ntoa(data[4:8])
            mac = data[18:24].hex(":")
            flags = int.from_bytes(data[32:36], sys.byteorder)
            records.append((operation, ip, mac, flags))
        return records

    def test_reads_eth0_and_reuses_entries_for_an_unchanged_book(self):
        neighbors = StaticNeighbors()
        self.path.assert_called_once_with("/sys/class/net/eth0/address")
        self.eth_address.read_text.assert_called_once_with(encoding="ascii")
        self.assertEqual(neighbors.mac, MACS[0])

        desired = {IPS[1]: MACS[1], IPS[2]: MACS[2]}
        neighbors.update(desired)
        self.assertEqual(self.requests(), [
            (SET_ARP, IPS[1], MACS[1], PERMANENT_COMPLETE),
            (SET_ARP, IPS[2], MACS[2], PERMANENT_COMPLETE),
        ])
        self.assertEqual(neighbors.entries, desired)
        self.open_socket.assert_called_once_with(socket.AF_INET, socket.SOCK_DGRAM)
        self.control_context.__exit__.assert_called_once()

        neighbors.update({IPS[2]: MACS[2], IPS[1]: MACS[1]})
        self.assertEqual(self.ioctl.call_count, 2)
        self.assertEqual(self.open_socket.call_count, 1)

    def test_updates_a_changed_mac_and_removes_obsolete_entries(self):
        neighbors = StaticNeighbors()
        neighbors.update({IPS[0]: MACS[0], IPS[1]: MACS[1]})
        self.ioctl.reset_mock()
        replacement_mac = "06:10:20:30:40:ef"
        neighbors.update({IPS[1]: replacement_mac, IPS[2]: MACS[2]})
        self.assertEqual(self.requests(), [
            (DELETE_ARP, IPS[0], MACS[0], 0),
            (SET_ARP, IPS[1], replacement_mac, PERMANENT_COMPLETE),
            (SET_ARP, IPS[2], MACS[2], PERMANENT_COMPLETE),
        ])
        self.assertEqual(neighbors.entries, {IPS[1]: replacement_mac, IPS[2]: MACS[2]})

        self.ioctl.reset_mock()
        neighbors.update({})
        neighbors.update({})
        self.assertEqual(self.requests(), [
            (DELETE_ARP, IPS[1], replacement_mac, 0),
            (DELETE_ARP, IPS[2], MACS[2], 0),
        ])
        self.assertEqual(neighbors.entries, {})

    def test_clear_forgets_entries_already_absent_in_the_kernel(self):
        neighbors = StaticNeighbors()
        neighbors.update({IPS[1]: MACS[1], IPS[2]: MACS[2]})
        self.ioctl.reset_mock()
        self.ioctl.side_effect = [OSError(errno.ENOENT, "absent"), OSError(errno.ENXIO, "absent")]
        neighbors.update({})
        self.assertEqual(self.requests(), [
            (DELETE_ARP, IPS[1], MACS[1], 0),
            (DELETE_ARP, IPS[2], MACS[2], 0),
        ])
        self.assertEqual(neighbors.entries, {})

    def test_add_failure_retains_the_entry_that_succeeded_and_retries_the_rest(self):
        neighbors = StaticNeighbors()
        desired = {IPS[1]: MACS[1], IPS[2]: MACS[2]}
        self.ioctl.side_effect = [0, OSError(errno.EPERM, "permission denied")]
        with self.assertRaisesRegex(OSError, r"172\.30\.66\.9.*NET_ADMIN"):
            neighbors.update(desired)
        self.assertEqual(neighbors.entries, {IPS[1]: MACS[1]})
        self.assertEqual(self.ioctl.call_count, 2)
        self.control_context.__exit__.assert_called_once()

        self.ioctl.reset_mock()
        self.ioctl.side_effect = None
        neighbors.update(desired)
        self.assertEqual(self.requests(), [(SET_ARP, IPS[2], MACS[2], PERMANENT_COMPLETE)])
        self.assertEqual(neighbors.entries, desired)

    def test_delete_failure_keeps_the_entry_for_a_future_retry(self):
        neighbors = StaticNeighbors()
        neighbors.update({IPS[1]: MACS[1]})
        self.ioctl.reset_mock()
        self.ioctl.side_effect = OSError(errno.EPERM, "permission denied")
        with self.assertRaisesRegex(OSError, r"cannot remove permanent ARP entry for 172\.30\.64\.6"):
            neighbors.update({IPS[2]: MACS[2]})
        self.assertEqual(self.requests(), [(DELETE_ARP, IPS[1], MACS[1], 0)])
        self.assertEqual(neighbors.entries, {IPS[1]: MACS[1]})

    def test_unsupported_platform_is_rejected_before_accessing_sysfs(self):
        with patch("src.neighbors.sys", SimpleNamespace(platform="win32")):
            with self.assertRaisesRegex(OSError, "requires a Linux node"):
                StaticNeighbors()
        self.path.assert_not_called()
        self.open_socket.assert_not_called()
        self.ioctl.assert_not_called()


class StaticArpValidationTests(unittest.TestCase):
    def test_mac_accepts_nonzero_unicast_and_normalizes_case(self):
        for mac in MACS:
            with self.subTest(mac=mac):
                self.assertEqual(normalize_mac(mac.upper()), mac)

    def test_mac_rejects_incorrect_encodings_and_non_unicast(self):
        for mac in (
            None, 123, "", "02-10-20-30-40-ab", "02:10:20:30:ab", "2:10:20:30:40:ab",
            "02:10:20:30:40:gg", "02:10:20:30:40:ab\n", "00:00:00:00:00:00",
            "01:00:5e:00:00:01", "ff:ff:ff:ff:ff:ff",
        ):
            with self.subTest(mac=mac), self.assertRaises(ValueError):
                normalize_mac(mac)

    def test_environment_switch_defaults_to_off_and_validates_values(self):
        with patch.dict(os.environ):
            os.environ.pop("LAB_STATIC_ARP", None)
            self.assertFalse(static_arp_enabled())
            for value, expected in (("0", False), ("1", True)):
                os.environ["LAB_STATIC_ARP"] = value
                self.assertIs(static_arp_enabled(), expected)
            for invalid in ("", "yes", "2", " 1"):
                with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "must be 0 or 1"):
                    os.environ["LAB_STATIC_ARP"] = invalid
                    static_arp_enabled()


class StaticArpControllerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.controller = Controller(self.root, NETWORK, static_arp=True)

    async def registration(self, address, message, *, stay_connected=False):
        reader = asyncio.StreamReader()
        reader.feed_data(json.dumps(message).encode("utf-8") + b"\n")
        writer = _wire_writer()
        writer.get_extra_info.return_value = (address, 49152)
        if stay_connected:
            acknowledged = asyncio.Event()
            writer.drain.side_effect = acknowledged.set
            task = asyncio.create_task(self.controller._register(reader, writer))

            async def close_connection():
                reader.feed_eof()
                await asyncio.wait_for(task, 5)

            self.addAsyncCleanup(close_connection)
            await asyncio.wait_for(acknowledged.wait(), 5)
        else:
            reader.feed_eof()
            await self.controller._register(reader, writer)
        return reader, writer

    async def test_registration_uses_tcp_ip_and_normalizes_mac_on_reconnect(self):
        message = {"type": "register", "udp_port": 9000, "mac": MACS[0].upper(), "ip": IPS[2]}
        reader, writer = await self.registration(IPS[0], message, stay_connected=True)
        self.assertEqual(_written_messages(writer), [{"type": "registered"}])
        initial = await self.controller._participants(1, 0.1)
        self.assertEqual(self.controller._mac_book(initial), {IPS[0]: MACS[0]})
        self.assertEqual(initial[0].address, ADDRESSES[0])

        _, duplicate = await self.registration(IPS[0], {**message, "mac": MACS[1]})
        rejected, = _written_messages(duplicate)
        self.assertEqual(rejected["type"], "error")
        self.assertIn("duplicate registration", rejected["detail"])
        self.assertEqual(self.controller._mac_book(initial), {IPS[0]: MACS[0]})

        self.controller.registrations_changed.clear()
        reader.feed_eof()
        await asyncio.wait_for(self.controller.registrations_changed.wait(), 5)
        self.assertEqual(self.controller.peers, {})

        _, writer = await self.registration(IPS[0], {**message, "mac": MACS[1]}, stay_connected=True)
        self.assertEqual(_written_messages(writer), [{"type": "registered"}])
        current = await self.controller._participants(1, 0.1)
        self.assertEqual(self.controller._mac_book(current), {IPS[0]: MACS[1]})

    async def test_registration_rejects_a_malformed_mac(self):
        for mac in ("01:00:5e:00:00:01", "02:10:20:30:40", None):
            with self.subTest(mac=mac):
                _, writer = await self.registration(IPS[0], {
                    "type": "register", "udp_port": 9000, "mac": mac,
                })
                reply, = _written_messages(writer)
                self.assertEqual(reply["type"], "error")
                self.assertIn("invalid MAC address", reply["detail"])
                self.assertEqual(self.controller.peers, {})

    async def test_static_arp_rejects_missing_or_duplicate_macs_and_bad_ips_before_prepare(self):
        config = RunConfig.from_message({"nodes": 2, "fanout": 1, "groups": "emulated"})
        for second, mac, detail in (
            (ADDRESSES[1], None, "unique IP and MAC"),
            (ADDRESSES[1], MACS[0], "unique IP and MAC"),
            ((IPS[0], 9001), MACS[1], "unique IP and MAC"),
            (("192.0.2.7", 9000), MACS[1], "inside LAB_NET"),
        ):
            with self.subTest(second=second, mac=mac):
                addresses = (ADDRESSES[0], second)
                peers = (Peer(addresses[0], _wire_writer(), MACS[0]),
                         Peer(addresses[1], _wire_writer(), mac))
                macs = self.controller._mac_book(peers)
                with self.assertRaisesRegex(ControlError, detail):
                    await self.controller._trial(config, "singlecast", 42, 17, set(), peers, addresses, macs)
                for peer in peers:
                    peer.writer.write.assert_not_called()

    async def test_prepare_includes_the_full_mac_book_only_when_enabled(self):
        config = RunConfig.from_message({"nodes": 3, "fanout": 1, "groups": "native", "down": 1})
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                controller = Controller(self.root, NETWORK, static_arp=enabled)
                peers = tuple(Peer(address, _wire_writer(), mac) for address, mac in zip(ADDRESSES, MACS))
                macs = controller._mac_book(peers)
                expected_reports = {
                    node_id: {
                        "down": node_id == 2, "first_ms": 10 if node_id == 1 else None,
                        "sent": 0, "queries": 0, "bytes_sent": 0, "duplicates": 0,
                        "dropped": 0, "socket_errors": 0,
                    }
                    for node_id in range(3)
                }
                exchange = Mock(drain=AsyncMock(), collect=AsyncMock(side_effect=[{}, {}, expected_reports]))
                with patch("src.controller.Attempt", return_value=exchange):
                    await controller._trial(config, "singlecast", 42, 17, {2}, peers, ADDRESSES, macs)
                for node_id, peer in enumerate(peers):
                    prepare, start = _written_messages(peer.writer)
                    self.assertEqual((prepare["type"], start["type"]), ("prepare", "start"))
                    self.assertEqual(prepare["node_id"], node_id)
                    self.assertEqual(prepare["down"], node_id == 2)
                    self.assertEqual(prepare["participants"], [list(address) for address in ADDRESSES])
                    self.assertEqual(prepare.get("macs"), dict(zip(IPS, MACS)) if enabled else None)

    def test_series_versions_the_address_book_when_a_mac_changes(self):
        config = RunConfig.from_message({"nodes": 3, "fanout": 1})
        initial = dict(zip(IPS, MACS))
        replaced = {**initial, IPS[1]: "06:10:20:30:40:ef"}
        with SeriesFiles(self.root, config, NETWORK, [], static_arp=True) as series:
            self.assertEqual(series.address_book(ADDRESSES, initial), 0)
            self.assertEqual(series.address_book(ADDRESSES, dict(initial)), 0)
            self.assertEqual(series.address_book(ADDRESSES, replaced), 1)
            metadata = json.loads((series.path / "config.json").read_text(encoding="utf-8"))
        self.assertIs(metadata["static_arp"], True)
        before, after = metadata["address_books"]
        self.assertEqual(metadata["participants"], before)
        self.assertEqual({entry["ip"]: entry["mac"] for entry in before}, initial)
        self.assertEqual({entry["ip"]: entry["mac"] for entry in after}, replaced)


class StaticArpNodeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.node = Node("controller", 9100, 9000, static_arp=True)
        self.node.neighbors = Mock(mac=MACS[0])
        self.prepare = {
            "type": "prepare", "trial_id": 17, "node_id": 0, "participants": ADDRESSES,
            "algorithm": "singlecast", "groups": "native", "fanout": 1, "seed": 42,
            "group_size": 10, "lab_net": NETWORK, "down": False, "loss": 0,
            "delay_ms": 0, "seconds": 1, "interval_ms": 100, "macs": dict(zip(IPS, MACS)),
        }

    async def test_registration_advertises_actual_udp_port_and_optional_mac(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                node = Node("controller", 9100, 9000, static_arp=enabled)
                if enabled:
                    node.neighbors = self.node.neighbors
                wire = Mock()
                wire.sock.getsockname.return_value = ("0.0.0.0", 19208)
                node.wire = wire
                reader = asyncio.StreamReader()
                reader.feed_data(b'{"type":"registered"}\n')
                reader.feed_eof()
                writer = _wire_writer()
                writer.get_extra_info.return_value = (IPS[0], 49152)
                with patch("src.node.asyncio.open_connection", return_value=(reader, writer)):
                    with self.assertRaises(EOFError):
                        await node._connect()
                expected = {"type": "register", "udp_port": 19208}
                if enabled:
                    expected["mac"] = MACS[0]
                self.assertEqual(_written_messages(writer), [expected])
                writer.close.assert_called_once()

    async def test_static_backend_is_created_only_when_enabled(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                node = Node("controller", 9100, 9000, static_arp=enabled)
                wire = Mock()
                with (patch("src.node.StaticNeighbors") as backend,
                      patch("src.node.open_udp", return_value=wire),
                      patch.object(node, "_connect", side_effect=asyncio.CancelledError)):
                    with self.assertRaises(asyncio.CancelledError):
                        await node.run()
                self.assertEqual(backend.call_count, int(enabled))
                wire.transport.close.assert_called_once()

    async def test_prepare_updates_remote_entries_before_sending_ready(self):
        writer = _wire_writer()
        events = []
        self.node.neighbors.update.side_effect = lambda desired: events.append(("update", desired))
        writer.write.side_effect = lambda data: events.append(("reply", json.loads(data)))
        macs = {**self.prepare["macs"], IPS[2]: MACS[2].upper()}
        await self.node._command({**self.prepare, "macs": macs}, ADDRESSES[0], writer)
        self.assertEqual(events, [
            ("update", {IPS[1]: MACS[1], IPS[2]: MACS[2]}),
            ("reply", {"type": "ready", "trial_id": 17, "node_id": 0}),
        ])
        await self.node._command({"type": "abort", "trial_id": 17}, ADDRESSES[0], writer)
        self.assertIsNone(self.node.trial)
        self.node.neighbors.update.assert_called_once()

    async def test_preparation_rejects_invalid_address_books_without_updating_cache(self):
        for changes, detail in (
            ({"macs": None}, "missing or inconsistent MAC"),
            ({"macs": {IPS[0]: MACS[0]}}, "missing or inconsistent MAC"),
            ({"macs": {**self.prepare["macs"], "192.0.2.7": MACS[1]}}, "missing or inconsistent MAC"),
            ({"macs": {**self.prepare["macs"], IPS[0]: MACS[1]}}, "missing or inconsistent MAC"),
            ({"macs": {**self.prepare["macs"], IPS[2]: "01:00:5e:00:00:01"}}, "nonzero unicast"),
            ({"participants": (ADDRESSES[0], (IPS[0], 9001), ADDRESSES[2]),
              "macs": {IPS[0]: MACS[0], IPS[2]: MACS[2]}}, "one address per node"),
            ({"participants": (*ADDRESSES[:2], ("192.0.2.7", 9000)),
              "macs": {IPS[0]: MACS[0], IPS[1]: MACS[1], "192.0.2.7": MACS[2]}}, "inside LAB_NET"),
            ({"participants": (*ADDRESSES[:2], ("::1", 9000)),
              "macs": {IPS[0]: MACS[0], IPS[1]: MACS[1], "::1": MACS[2]}}, "::1"),
        ):
            with self.subTest(changes=changes):
                writer = _wire_writer()
                await self.node._command({**self.prepare, **changes}, ADDRESSES[0], writer)
                reply, = _written_messages(writer)
                self.assertEqual(reply["type"], "error")
                self.assertIn(detail, reply["detail"])
                self.assertIsNone(self.node.trial)
                self.node.neighbors.update.assert_not_called()

    async def test_cache_error_is_reported_as_a_preparation_failure(self):
        self.node.neighbors.update.side_effect = OSError("permission denied")
        writer = _wire_writer()
        await self.node._command(self.prepare, ADDRESSES[0], writer)
        self.assertEqual(_written_messages(writer), [{
            "type": "error", "trial_id": 17, "node_id": 0,
            "detail": "prepare: permission denied",
        }])
        self.assertIsNone(self.node.trial)

    async def test_disabled_node_accepts_prepare_without_a_mac_book(self):
        node = Node("controller", 9100, 9000)
        writer = _wire_writer()
        command = {name: value for name, value in self.prepare.items() if name != "macs"}
        await node._command(command, ADDRESSES[0], writer)
        self.assertEqual(_written_messages(writer), [{"type": "ready", "trial_id": 17, "node_id": 0}])
        self.assertIsNone(node.neighbors)

        writer = _wire_writer()
        await node._command(self.prepare, ADDRESSES[0], writer)
        reply, = _written_messages(writer)
        self.assertEqual(reply["type"], "error")
        self.assertIn("LAB_STATIC_ARP is disabled", reply["detail"])
        self.assertIsNone(node.trial)

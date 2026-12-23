import asyncio
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from src.control import ControlError
from src.node import Node
from src.transport import encode_packet


ADDRESSES = tuple(("127.0.0.1", port) for port in range(19100, 19106))


class NodeLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.node = Node("127.0.0.1", 0, 0)
        self.node.wire = Mock()
        self.now = 10.0
        clock = SimpleNamespace(perf_counter=lambda: self.now)
        self.enterContext(patch("src.node.time", clock))

    def prepare(self, **changes):
        command = {
            "trial_id": 25,
            "node_id": 2,
            "participants": ADDRESSES,
            "algorithm": "pull",
            "groups": "emulated",
            "fanout": 1,
            "seed": 42,
            "group_size": 2,
            "lab_net": "172.30.64.0/22",
            "down": False,
            "loss": 0.0,
            "delay_ms": 0.0,
            "seconds": 0.375,
            "interval_ms": 125,
            **changes,
        }
        node_id = command["node_id"]
        trial = self.node._prepare(command, ADDRESSES[node_id])
        self.node.trial = trial
        trial.start = 10.0
        trial.end = trial.start + trial.duration
        return trial

    async def advance_to(self, deadline):
        self.assertGreaterEqual(deadline, self.now)
        self.now = deadline

    def test_filters_invalid_packets_before_sampling_loss(self):
        trial = self.prepare(loss=1)
        trial.losses = Mock()
        trial.losses.random.return_value = 0.5
        for data, sender in (
            (b"\x00" * 8 + b"X", ADDRESSES[0]),
            (encode_packet(24, b"D"), ADDRESSES[0]),
            (encode_packet(25, b"D")[:-1], ADDRESSES[0]),
            (encode_packet(25, b"D"), ("127.0.0.1", 19199)),
            (encode_packet(25, b"D"), ADDRESSES[2]),
        ):
            self.node._receive(data, sender)
        self.assertIsNone(trial.first_ms)
        self.assertFalse(trial.state.informed)
        self.assertEqual(trial.counters.dropped, 0)
        trial.losses.random.assert_not_called()

        self.node._receive(encode_packet(25, b"D"), ADDRESSES[0])
        self.node._receive(encode_packet(25, b"Q"), ADDRESSES[0])
        self.assertEqual(trial.losses.random.call_count, 2)
        self.assertEqual(trial.counters.dropped, 2)
        self.assertIsNone(trial.first_ms)
        self.node.wire.transport.sendto.assert_not_called()

    def test_first_delivery_survives_duplicates_and_window_end_is_excluded(self):
        trial = self.prepare()
        data = encode_packet(25, b"D")
        self.now = 9.875
        self.node._receive(data, ADDRESSES[0])
        self.assertIsNone(trial.first_ms)
        self.now = 10.0
        self.node._receive(data, ADDRESSES[0])
        self.assertEqual(trial.first_ms, 0.0)
        self.now = 10.125
        self.node._receive(data, ADDRESSES[1])
        self.assertEqual(trial.first_ms, 0.0)
        self.assertEqual(trial.counters.duplicates, 1)
        self.now = trial.end
        self.node._receive(data, ADDRESSES[0])
        self.assertEqual(trial.counters.duplicates, 1)
        self.assertEqual(trial.first_ms, 0.0)

    def test_pull_can_reply_to_query_without_waiting_for_a_tick(self):
        trial = self.prepare()
        query = encode_packet(25, b"Q")
        self.node._receive(query, ADDRESSES[1])
        self.node.wire.transport.sendto.assert_not_called()
        self.node._receive(encode_packet(25, b"D"), ADDRESSES[0])
        self.node._receive(query, ADDRESSES[1])
        self.node.wire.transport.sendto.assert_called_once_with(encode_packet(25, b"D"), ADDRESSES[1])
        self.assertEqual(trial.counters.sent, 1)
        self.assertEqual(trial.counters.queries, 0)
        self.assertEqual(trial.counters.bytes_sent, 128)

    def test_delay_is_non_blocking_and_delivery_uses_processing_time(self):
        trial = self.prepare(delay_ms=125)
        handles = [Mock(spec=asyncio.TimerHandle) for _ in range(2)]
        loop = Mock()
        loop.call_later.side_effect = handles
        with patch("src.node.asyncio.get_running_loop", return_value=loop):
            self.node._receive(encode_packet(25, b"D"), ADDRESSES[0])
            self.assertIsNone(trial.first_ms)
            self.assertEqual(trial.pending, {handles[0]})
            delay, callback = loop.call_later.call_args.args
            self.assertEqual(delay, 0.125)
            self.now = 10.125
            callback()
            self.assertEqual(trial.first_ms, 125)
            self.assertEqual(trial.pending, set())

            self.now = 10.25
            self.node._receive(encode_packet(25, b"D"), ADDRESSES[0])
            _, expired = loop.call_later.call_args.args
        self.now = trial.end
        expired()
        self.assertEqual(trial.first_ms, 125)
        self.assertEqual(trial.counters.duplicates, 0)
        self.assertEqual(trial.pending, set())

    async def test_reset_cancels_pending_delivery_and_filters_previous_trial(self):
        old = self.prepare(delay_ms=125)
        handle = Mock(spec=asyncio.TimerHandle)
        loop = Mock()
        loop.call_later.return_value = handle
        with patch("src.node.asyncio.get_running_loop", return_value=loop):
            self.node._receive(encode_packet(25, b"D"), ADDRESSES[0])
        delayed = loop.call_later.call_args.args[1]
        self.assertEqual(old.pending, {handle})
        await self.node._reset()
        self.assertIsNone(self.node.trial)
        self.assertEqual(old.pending, set())
        handle.cancel.assert_called_once()

        current = self.prepare(trial_id=26)
        self.now = 10.125
        delayed()
        self.node._receive(encode_packet(25, b"D"), ADDRESSES[0])
        self.assertFalse(current.state.informed)
        self.assertIsNone(current.first_ms)
        self.assertEqual(current.counters.sent, 0)
        self.assertEqual(current.counters.duplicates, 0)
        self.node._receive(encode_packet(26, b"D"), ADDRESSES[0])
        self.assertEqual(current.first_ms, 125)

    async def test_broadcast_pull_waits_one_interval_and_has_no_tick_at_end(self):
        trial = self.prepare(algorithm="broadcast_pull")
        timeline = []
        self.node.wire.transport.sendto.side_effect = (
            lambda payload, address: timeline.append((self.now, payload[8:9], address))
        )
        with patch("src.node.sleep_until", side_effect=self.advance_to):
            await self.node._run_strategy(trial, trial.start)
        self.assertEqual([(time, kind) for time, kind, _ in timeline],
                         [(10.125, b"Q"), (10.25, b"Q")])
        self.assertTrue(all(address in trial.allowed_senders for _, _, address in timeline))
        self.assertEqual(trial.counters.queries, 2)
        self.assertEqual(trial.counters.bytes_sent, 18)

    async def test_down_node_stays_on_control_plane_but_ignores_udp(self):
        trial = self.prepare(down=True, loss=1, algorithm="push_pull")
        self.node._receive(encode_packet(25, b"D"), ADDRESSES[0])
        self.assertEqual(trial.counters.dropped, 0)
        self.assertIsNone(trial.first_ms)
        writer = Mock()
        writer.drain = AsyncMock()
        with patch("src.node.sleep_until", side_effect=self.advance_to):
            await self.node._measure(trial, writer)
        started, report = (json.loads(entry.args[0]) for entry in writer.write.call_args_list)
        self.assertEqual(started, {"type": "started", "trial_id": 25, "node_id": 2})
        self.assertEqual(report, {
            "type": "report", "trial_id": 25, "node_id": 2, "down": True, "first_ms": None,
            "sent": 0, "queries": 0, "bytes_sent": 0, "duplicates": 0, "dropped": 0,
            "socket_errors": 0,
        })
        self.node.wire.transport.sendto.assert_not_called()

    async def test_native_multicast_joins_last_group_and_releases_it_on_abort(self):
        trial = self.prepare(node_id=5, algorithm="multicast", groups="native")
        self.node.wire.join_group.assert_called_once_with("239.192.0.3", "127.0.0.1")
        self.assertEqual(trial.state.groups[-1].members, (ADDRESSES[5],))
        abort = {"type": "abort", "trial_id": 25}
        await self.node._command(abort, ADDRESSES[5], Mock())
        self.node.wire.leave_group.assert_called_once_with("239.192.0.3", "127.0.0.1")
        self.assertIsNone(self.node.trial)

    async def test_missed_start_reports_an_error_and_discards_the_trial(self):
        trial = self.prepare()
        trial.start = None
        self.now = 10.125
        writer = Mock()
        writer.drain = AsyncMock()
        command = {"type": "start", "trial_id": 25, "start": 10.0}
        await self.node._command(command, ADDRESSES[2], writer)
        writer.write.assert_called_once()
        self.assertEqual(json.loads(writer.write.call_args.args[0]), {
            "type": "error", "trial_id": 25, "node_id": 2, "detail": "missed or invalid start",
        })
        self.assertIsNone(self.node.trial)
        self.node.wire.transport.sendto.assert_not_called()

    def test_native_group_sends_use_the_group_address_without_unicast_fallback(self):
        for algorithm, destinations in (
            ("multicast", [("239.192.0.1", 19101), ("239.192.0.2", 19103), ("239.192.0.3", 19105)]),
            ("broadcast", [("172.30.67.255", 19101)]),
        ):
            with self.subTest(algorithm=algorithm):
                self.node.wire.reset_mock()
                trial = self.prepare(node_id=0, algorithm=algorithm, groups="native")
                self.node._send(trial, trial.strategy.on_start(trial.state))
                calls = self.node.wire.transport.sendto.call_args_list
                self.assertEqual([entry.args[1] for entry in calls], destinations)
                self.assertEqual(trial.counters.sent, len(destinations))
                self.assertEqual(trial.counters.bytes_sent, 128 * len(destinations))

    def test_native_multicast_reports_unavailable_membership(self):
        self.node.wire.join_group.side_effect = OSError("test join failure")
        with self.assertRaisesRegex(ControlError, "cannot join IPv4 multicast group 239.192.0.3"):
            self.prepare(node_id=5, algorithm="multicast", groups="native")
        self.node.wire.transport.sendto.assert_not_called()
        self.assertIsNone(self.node.trial)

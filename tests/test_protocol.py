import asyncio
import ipaddress
import random
import socket
import unittest
from unittest.mock import Mock, call

from src.algorithms import Group, STRATEGIES, State, multicast_groups
from src.config import RunConfig
from src.control import ControlError, message_bytes, read_message
from src.faults import algorithm_order, disabled_nodes, loss_rng, neighbor_rng
from src.transport import UDPWire, decode_packet, encode_packet


ADDRESSES = tuple(("127.0.0.1", port) for port in range(19000, 19006))


def _state(node_id=0, informed=True, groups=()):
    return State(
        node_id=node_id,
        informed=informed,
        receivers=ADDRESSES[1:],
        neighbors=tuple(address for index, address in enumerate(ADDRESSES) if index != node_id),
        fanout=3,
        rng=random.Random(42),
        groups=groups,
    )


def _actions(actions):
    return [(action.target, action.kind) for action in actions]


class StrategyTests(unittest.TestCase):
    def test_singlecast_sends_to_every_receiver_only_at_source_start(self):
        strategy = STRATEGIES["singlecast"]()
        source = _state()
        self.assertEqual(_actions(strategy.on_start(source)),
                         [(address, b"D") for address in ADDRESSES[1:]])
        self.assertEqual(strategy.on_start(_state(1, informed=True)), [])
        self.assertEqual(strategy.on_tick(source), [])
        self.assertEqual(strategy.on_message(source, b"Q", ADDRESSES[1]), [])

    def test_multicast_partitions_receivers_with_a_partial_last_group(self):
        groups = multicast_groups(ADDRESSES[1:], 2)
        expected = (
            Group("239.192.0.1", ADDRESSES[1:3]),
            Group("239.192.0.2", ADDRESSES[3:5]),
            Group("239.192.0.3", ADDRESSES[5:]),
        )
        self.assertEqual(groups, expected)
        strategy = STRATEGIES["multicast"]()
        source = _state(groups=groups)
        self.assertEqual(_actions(strategy.on_start(source)), [(group, b"D") for group in expected])
        self.assertEqual(strategy.on_start(_state(5, informed=False, groups=groups)), [])
        self.assertEqual(strategy.on_tick(source), [])

    def test_broadcast_sends_one_group_only_at_source_start(self):
        subnet = ipaddress.IPv4Network("172.30.64.0/22")
        group = Group(str(subnet.broadcast_address), ADDRESSES[1:])
        strategy = STRATEGIES["broadcast"]()
        source = _state(groups=(group,))
        self.assertEqual(_actions(strategy.on_start(source)), [(group, b"D")])
        self.assertEqual(strategy.on_start(_state(1, informed=True, groups=(group,))), [])
        self.assertEqual(strategy.on_tick(source), [])
        self.assertEqual(strategy.on_message(source, b"Q", ADDRESSES[1]), [])

    def test_push_resamples_distinct_neighbors_in_each_tick(self):
        strategy = STRATEGIES["push"]()
        receiver = _state(2, informed=False)
        self.assertEqual(strategy.on_start(receiver), [])
        self.assertEqual(strategy.on_tick(receiver), [])
        receiver.informed = True
        first = _actions(strategy.on_tick(receiver))
        second = _actions(strategy.on_tick(receiver))
        self.assertEqual(first, [(ADDRESSES[index], b"D") for index in (0, 5, 3)])
        self.assertEqual(second, [(ADDRESSES[index], b"D") for index in (3, 1, 0)])
        for sends in (first, second):
            targets = {address for address, _ in sends}
            self.assertEqual(len(targets), 3)
            self.assertNotIn(ADDRESSES[2], targets)
        self.assertEqual(strategy.on_message(receiver, b"Q", ADDRESSES[3]), [])

    def test_pull_queries_when_uninformed_and_replies_only_when_informed(self):
        strategy = STRATEGIES["pull"]()
        receiver = _state(2, informed=False)
        sender = ADDRESSES[1]
        self.assertEqual(strategy.on_start(receiver), [])
        self.assertEqual(strategy.on_message(receiver, b"Q", sender), [])
        self.assertEqual(_actions(strategy.on_tick(receiver)),
                         [(ADDRESSES[index], b"Q") for index in (0, 5, 3)])
        receiver.informed = True
        self.assertEqual(strategy.on_tick(receiver), [])
        self.assertEqual(_actions(strategy.on_message(receiver, b"Q", sender)), [(sender, b"D")])
        self.assertEqual(strategy.on_message(receiver, b"D", sender), [])

    def test_push_pull_switches_tick_kind_and_replies_between_ticks(self):
        strategy = STRATEGIES["push_pull"]()
        receiver = _state(2, informed=False)
        sender = ADDRESSES[1]
        self.assertEqual(strategy.on_start(receiver), [])
        self.assertEqual(strategy.on_message(receiver, b"Q", sender), [])
        self.assertEqual(_actions(strategy.on_tick(receiver)),
                         [(ADDRESSES[index], b"Q") for index in (0, 5, 3)])
        receiver.informed = True
        self.assertEqual(_actions(strategy.on_message(receiver, b"Q", sender)), [(sender, b"D")])
        self.assertEqual(_actions(strategy.on_tick(receiver)),
                         [(ADDRESSES[index], b"D") for index in (3, 1, 0)])

    def test_broadcast_pull_combines_source_broadcast_and_uninformed_queries(self):
        strategy = STRATEGIES["broadcast_pull"]()
        group = Group("172.30.67.255", ADDRESSES[1:])
        source = _state(groups=(group,))
        receiver = _state(2, informed=False, groups=(group,))
        self.assertEqual(_actions(strategy.on_start(source)), [(group, b"D")])
        self.assertEqual(strategy.on_start(receiver), [])
        self.assertEqual(strategy.on_tick(source), [])
        self.assertEqual(_actions(strategy.on_tick(receiver)),
                         [(ADDRESSES[index], b"Q") for index in (0, 5, 3)])
        self.assertEqual(_actions(strategy.on_message(source, b"Q", ADDRESSES[2])),
                         [(ADDRESSES[2], b"D")])
        receiver.informed = True
        self.assertEqual(strategy.on_tick(receiver), [])


class FaultStreamTests(unittest.TestCase):
    def test_fixed_seed_is_reproducible_across_strategies(self):
        selected = disabled_nodes(101, 10, 42)
        self.assertEqual(selected, disabled_nodes(101, 10, 42))
        self.assertEqual(len(set(selected)), 10)
        self.assertTrue(all(1 <= node_id <= 100 for node_id in selected))
        self.assertNotEqual(selected, disabled_nodes(101, 10, 43))
        self.assertEqual(disabled_nodes(2, 0, 42), [])
        algorithms = tuple(STRATEGIES)
        order = algorithm_order(algorithms, 42)
        self.assertEqual(order, algorithm_order(algorithms, 42))
        self.assertCountEqual(order, algorithms)
        self.assertNotEqual(order, list(algorithms))

    def test_loss_draws_do_not_change_neighbor_selection(self):
        first = _state(2, informed=True)
        first.rng = neighbor_rng(42, 2)
        second = _state(2, informed=True)
        second.rng = neighbor_rng(42, 2)
        loss = loss_rng(42, 2)
        replay = loss_rng(42, 2)
        self.assertEqual([loss.random() for _ in range(4)], [replay.random() for _ in range(4)])
        strategy = STRATEGIES["push"]()
        for _ in range(6):
            for _ in range(11):
                loss.random()
            self.assertEqual(strategy.on_tick(first), strategy.on_tick(second))
        self.assertNotEqual(first.rng.random(), loss.random())
        self.assertNotEqual(neighbor_rng(42, 2).random(), neighbor_rng(42, 3).random())


class UdpProtocolTests(unittest.TestCase):
    def test_wire_header_is_unsigned_network_order_and_datagrams_have_exact_sizes(self):
        trial_id = 0x0123456789ABCDEF
        header = bytes.fromhex("0123456789abcdef")
        self.assertEqual(encode_packet(trial_id, b"Q"), header + b"Q")
        data = encode_packet(trial_id, b"D")
        self.assertEqual(len(data), 128)
        self.assertEqual(data[:9], header + b"D")
        decoded_query = decode_packet(header + b"Q")
        decoded_data = decode_packet(header + b"D" + b"x" * 119)
        self.assertEqual((decoded_query.trial_id, decoded_query.kind), (trial_id, b"Q"))
        self.assertEqual((decoded_data.trial_id, decoded_data.kind), (trial_id, b"D"))
        self.assertEqual(decode_packet(b"\xff" * 8 + b"Q").trial_id, (1 << 64) - 1)

    def test_invalid_type_and_wrong_length_are_rejected(self):
        header = bytes(8)
        for data in (
            b"", header, header + b"D", header + b"Q\0", header + b"?",
            header + b"D" + bytes(118), header + b"D" + bytes(120),
            header + b"Q" + bytes(119), header + b"?" + bytes(119),
        ):
            with self.subTest(length=len(data), kind=data[8:9]):
                self.assertIsNone(decode_packet(data))
        with self.assertRaises(ValueError):
            encode_packet(7, b"?")

    def test_multicast_membership_and_udp_error_callbacks(self):
        sock = Mock(spec=socket.socket)
        on_packet, on_error = Mock(), Mock()
        wire = UDPWire(sock, on_packet, on_error)
        group = "239.192.0.2"
        interface = "172.30.64.4"
        membership = bytes((239, 192, 0, 2, 172, 30, 64, 4))
        wire.multicast_interface(interface)
        wire.join_group(group, interface)
        wire.leave_group(group, interface)
        self.assertEqual(sock.setsockopt.call_args_list, [
            call(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, bytes((172, 30, 64, 4))),
            call(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1),
            call(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership),
            call(socket.IPPROTO_IP, socket.IP_DROP_MEMBERSHIP, membership),
        ])
        wire.datagram_received(b"x", ADDRESSES[1])
        on_packet.assert_called_once_with(b"x", ADDRESSES[1])
        error = OSError("test socket error")
        wire.error_received(error)
        on_error.assert_called_once_with(error)


class TcpProtocolTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def reader_for(data):
        reader = asyncio.StreamReader()
        reader.feed_data(data)
        reader.feed_eof()
        return reader

    async def test_control_reads_one_json_object_per_line(self):
        registration = {"type": "register", "udp_port": 9000}
        report = {"type": "report", "first_ms": None}
        encoded = message_bytes(registration) + message_bytes(report)
        self.assertEqual(encoded.count(b"\n"), 2)
        reader = self.reader_for(encoded)
        self.assertEqual(await read_message(reader), registration)
        self.assertEqual(await read_message(reader), report)
        with self.assertRaises(EOFError):
            await read_message(reader)

    async def test_control_rejects_malformed_and_non_object_messages(self):
        for data in (b"[]\n", b"42\n", b'{"a":1}', b"{\n", b"\xff\n"):
            with self.subTest(data=data), self.assertRaises(ControlError):
                await read_message(self.reader_for(data))


class ControllerConfigTests(unittest.TestCase):
    def test_boundary_values_and_group_modes(self):
        for groups in ("native", "emulated"):
            with self.subTest(groups=groups):
                config = RunConfig.from_message(
                    {"nodes": 2, "fanout": 1, "down": 0, "loss": 1, "groups": groups,
                     "algorithms": ["singlecast"], "delay_ms": 0, "retries": 0}
                )
                self.assertEqual(config.algorithms, ("singlecast",))
                self.assertEqual(config.loss, 1)

    def test_control_config_rejects_invalid_values_without_argparse(self):
        for name, value in (
            ("nodes", True), ("fanout", 3.0), ("loss", True), ("delay_ms", float("nan")),
            ("seconds", 1e306), ("registration_timeout", 0), ("control_timeout", -1),
            ("retries", -1), ("groups", "unknown"), ("algorithms", "singlecast"),
            ("algorithms", []), ("algorithms", ["singlecast", "singlecast"]),
            ("algorithms", ["new"]), ("unknown_field", 1),
        ):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                RunConfig.from_message({name: value})

"""IPv4 UDP packet format and socket setup."""

import asyncio
import socket
import struct
import sys
from collections.abc import Callable
from dataclasses import dataclass

Address = tuple[str, int]
UDP_PORT = 9000
HEADER = struct.Struct("!Qc")
DATA = b"D"
QUERY = b"Q"
DATA_SIZE = 128
QUERY_SIZE = HEADER.size
DATA_PAYLOAD = bytes(DATA_SIZE - HEADER.size)


@dataclass(frozen=True, slots=True)
class Packet:
    trial_id: int
    kind: bytes


def encode_packet(trial_id: int, kind: bytes) -> bytes:
    if kind == DATA:
        return HEADER.pack(trial_id, kind) + DATA_PAYLOAD
    if kind == QUERY:
        return HEADER.pack(trial_id, kind)
    raise ValueError(f"unknown UDP packet type: {kind!r}")


def decode_packet(data: bytes) -> Packet | None:
    if len(data) not in (DATA_SIZE, QUERY_SIZE):
        return None
    trial_id, kind = HEADER.unpack_from(data)
    expected_kind = DATA if len(data) == DATA_SIZE else QUERY
    return Packet(trial_id, kind) if kind == expected_kind else None


class UDPWire(asyncio.DatagramProtocol):
    def __init__(
        self,
        sock: socket.socket,
        on_packet: Callable[[bytes, Address], None],
        on_error: Callable[[Exception], None],
    ) -> None:
        self.sock = sock
        self.on_packet = on_packet
        self.on_error = on_error
        self.transport: asyncio.DatagramTransport

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport

    def datagram_received(self, data: bytes, addr: Address) -> None:
        self.on_packet(data, addr)

    def error_received(self, exc: Exception) -> None:
        self.on_error(exc)

    def multicast_interface(self, ip: str) -> None:
        self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(ip))
        self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)

    def join_group(self, group: str, ip: str) -> None:
        membership = socket.inet_aton(group) + socket.inet_aton(ip)
        self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership)

    def leave_group(self, group: str, ip: str) -> None:
        membership = socket.inet_aton(group) + socket.inet_aton(ip)
        self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_DROP_MEMBERSHIP, membership)


async def open_udp(
    bind_ip: str,
    port: int,
    on_packet: Callable[[bytes, Address], None],
    on_error: Callable[[Exception], None],
) -> UDPWire:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        if sys.platform == "linux":
            # Linux otherwise also delivers traffic for groups joined by other sockets.
            multicast_all = getattr(socket, "IP_MULTICAST_ALL", 49)
            sock.setsockopt(socket.IPPROTO_IP, multicast_all, 0)
        sock.bind((bind_ip, port))
        sock.setblocking(False)
        wire = UDPWire(sock, on_packet, on_error)
        await asyncio.get_running_loop().create_datagram_endpoint(lambda: wire, sock=sock)
    except BaseException:
        sock.close()
        raise
    return wire

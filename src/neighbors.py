"""Permanent IPv4 neighbors for participants on a dedicated Linux bridge."""

import errno
import re
import socket
import struct
import sys
from pathlib import Path

SIOCDARP = 0x8953
SIOCSARP = 0x8955
ATF_COM = 0x02
ATF_PERM = 0x04
ARPHRD_ETHER = 1
# Linux struct arpreq: protocol sockaddr, Ethernet sockaddr, flags, netmask, device.
ARP_REQUEST = struct.Struct("=H2x4s8xH6s8xi16x16s")


def normalize_mac(value: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}", value) is None:
        raise ValueError("expected a colon-separated Ethernet MAC address")
    mac = value.lower()
    if int(mac[:2], 16) & 1 or mac == "00:00:00:00:00:00":
        raise ValueError("expected a nonzero unicast Ethernet MAC address")
    return mac


class StaticNeighbors:
    def __init__(self) -> None:
        if sys.platform != "linux":
            raise OSError("LAB_STATIC_ARP requires a Linux node on the lab bridge")
        self.mac = normalize_mac(Path("/sys/class/net/eth0/address").read_text(encoding="ascii").strip())
        self.entries: dict[str, str] = {}

    def update(self, desired: dict[str, str]) -> None:
        if desired == self.entries:
            return
        import fcntl

        def request(ip: str, mac: str, flags: int) -> bytes:
            return ARP_REQUEST.pack(
                socket.AF_INET, socket.inet_aton(ip), ARPHRD_ETHER,
                bytes.fromhex(mac.replace(":", "")), flags, b"eth0",
            )

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as control:
            for ip in sorted(self.entries.keys() - desired.keys()):
                try:
                    fcntl.ioctl(control, SIOCDARP, request(ip, self.entries[ip], 0))
                except OSError as exc:
                    if exc.errno not in (errno.ENOENT, errno.ENXIO):
                        raise OSError(f"cannot remove permanent ARP entry for {ip} on eth0: {exc}") from exc
                del self.entries[ip]

            for ip, mac in desired.items():
                if self.entries.get(ip) == mac:
                    continue
                try:
                    fcntl.ioctl(control, SIOCSARP, request(ip, mac, ATF_COM | ATF_PERM))
                except OSError as exc:
                    raise OSError(f"cannot add permanent ARP entry for {ip} on eth0 (check NET_ADMIN): {exc}") from exc
                self.entries[ip] = mac

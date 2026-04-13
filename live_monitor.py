from __future__ import annotations

import socket
import time
from collections import Counter
from dataclasses import dataclass

import pandas as pd
import psutil

from utils import LIVE_FEATURE_COLUMNS


COMMON_PORT_SERVICES = {
    20: "ftp-data",
    21: "ftp",
    22: "ssh",
    23: "telnet",
    25: "smtp",
    53: "dns",
    67: "dhcp",
    68: "dhcp",
    69: "tftp",
    80: "http",
    110: "pop3",
    123: "ntp",
    135: "rpc",
    137: "netbios",
    138: "netbios",
    139: "netbios",
    143: "imap",
    161: "snmp",
    389: "ldap",
    443: "https",
    445: "smb",
    465: "smtps",
    587: "smtp",
    993: "imaps",
    995: "pop3s",
    1433: "sql",
    1521: "oracle",
    3306: "mysql",
    3389: "rdp",
    5432: "postgres",
    5900: "vnc",
    8080: "http",
    8443: "https",
}


def _protocol_name(connection) -> str:
    if connection.type == socket.SOCK_STREAM:
        return "tcp"
    if connection.type == socket.SOCK_DGRAM:
        return "udp"
    return "other"


def _service_name(port: int) -> str:
    if port in COMMON_PORT_SERVICES:
        return COMMON_PORT_SERVICES[port]
    if port == 0:
        return "unknown"
    if 1 <= port <= 1023:
        return "system"
    if 1024 <= port <= 49151:
        return "registered"
    return "dynamic"


@dataclass
class MonitorSnapshot:
    timestamp: float
    bytes_sent: int
    bytes_recv: int
    packets_sent: int
    packets_recv: int


class LiveFeatureMonitor:
    def __init__(self) -> None:
        self.previous_snapshot = self._take_snapshot()

    @staticmethod
    def _take_snapshot() -> MonitorSnapshot:
        counters = psutil.net_io_counters()
        return MonitorSnapshot(
            timestamp=time.time(),
            bytes_sent=int(counters.bytes_sent),
            bytes_recv=int(counters.bytes_recv),
            packets_sent=int(counters.packets_sent),
            packets_recv=int(counters.packets_recv),
        )

    def collect_features(self, interval_seconds: float = 3.0) -> pd.DataFrame:
        current_snapshot = self._take_snapshot()
        elapsed = max(current_snapshot.timestamp - self.previous_snapshot.timestamp, interval_seconds, 1.0)

        delta_bytes_sent = max(current_snapshot.bytes_sent - self.previous_snapshot.bytes_sent, 0)
        delta_bytes_recv = max(current_snapshot.bytes_recv - self.previous_snapshot.bytes_recv, 0)
        delta_packets_sent = max(current_snapshot.packets_sent - self.previous_snapshot.packets_sent, 0)
        delta_packets_recv = max(current_snapshot.packets_recv - self.previous_snapshot.packets_recv, 0)

        try:
            connections = psutil.net_connections(kind="inet")
        except (psutil.AccessDenied, psutil.Error):
            connections = []
        active_connections = [connection for connection in connections if connection.raddr]
        established_connections = [
            connection for connection in active_connections if connection.status == psutil.CONN_ESTABLISHED
        ]

        protocol_counter = Counter(_protocol_name(connection) for connection in active_connections)
        dominant_protocol = protocol_counter.most_common(1)[0][0] if protocol_counter else "tcp"

        destination_ports = [
            int(connection.raddr.port)
            for connection in active_connections
            if getattr(connection.raddr, "port", None) is not None
        ]
        dominant_port = Counter(destination_ports).most_common(1)[0][0] if destination_ports else 0
        dominant_service = _service_name(dominant_port)

        feature_row = {
            "dur": round(elapsed, 3),
            "spkts": delta_packets_sent,
            "dpkts": delta_packets_recv,
            "sbytes": delta_bytes_sent,
            "dbytes": delta_bytes_recv,
            "rate": round((delta_bytes_sent + delta_bytes_recv) / elapsed, 3),
            "proto": dominant_protocol,
            "service": dominant_service,
            "connection_count": len(active_connections),
            "established_connection_count": len(established_connections),
        }

        self.previous_snapshot = current_snapshot
        return pd.DataFrame([feature_row], columns=LIVE_FEATURE_COLUMNS)

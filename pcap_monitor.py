from __future__ import annotations

import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import psutil

from live_monitor import COMMON_PORT_SERVICES


def _service_name(port: int) -> str:
    if port in COMMON_PORT_SERVICES:
        return COMMON_PORT_SERVICES[port]
    if port <= 0:
        return "unknown"
    if 1 <= port <= 1023:
        return "system"
    if 1024 <= port <= 49151:
        return "registered"
    return "dynamic"


def get_local_ips() -> set[str]:
    ips: set[str] = set()
    for addrs in psutil.net_if_addrs().values():
        for addr in addrs:
            if addr.family.name in {"AF_INET", "AF_INET6"}:
                ip = str(addr.address).split("%")[0]
                ips.add(ip)
    ips.add("127.0.0.1")
    ips.add("::1")
    return ips


@dataclass
class FlowStats:
    local_ip: str
    local_port: int
    remote_ip: str
    remote_port: int
    proto: str
    start_ts: float
    last_ts: float
    spkts: int = 0
    dpkts: int = 0
    sbytes: int = 0
    dbytes: int = 0
    sttl_sum: int = 0
    sttl_n: int = 0
    dttl_sum: int = 0
    dttl_n: int = 0
    seen_syn: bool = False
    seen_synack: bool = False
    seen_ack: bool = False
    seen_fin: bool = False
    seen_rst: bool = False

    def update_directional(self, outgoing: bool, size: int, ttl: int | None) -> None:
        now = time.time()
        self.last_ts = now
        if outgoing:
            self.spkts += 1
            self.sbytes += size
            if ttl is not None:
                self.sttl_sum += int(ttl)
                self.sttl_n += 1
        else:
            self.dpkts += 1
            self.dbytes += size
            if ttl is not None:
                self.dttl_sum += int(ttl)
                self.dttl_n += 1

    def update_tcp_flags(self, syn: bool, ack: bool, fin: bool, rst: bool, outgoing: bool) -> None:
        if syn and not ack:
            self.seen_syn = True
        if syn and ack:
            self.seen_synack = True
        if ack and not syn:
            self.seen_ack = True
        if fin:
            self.seen_fin = True
        if rst:
            self.seen_rst = True

    def state(self) -> str:
        # Coarse approximation mapped into UNSW-like categories.
        if self.seen_rst:
            return "rst"
        if self.seen_fin:
            return "fin"
        if self.seen_syn and not self.seen_synack:
            return "req"
        if self.seen_synack and self.seen_ack:
            return "con"
        return "int"

    def to_feature_row(self) -> dict[str, Any]:
        dur = max(self.last_ts - self.start_ts, 0.001)
        total_bytes = self.sbytes + self.dbytes
        service_port = self._best_service_port()
        return {
            "dur": round(dur, 6),
            "spkts": int(self.spkts),
            "dpkts": int(self.dpkts),
            "sbytes": int(self.sbytes),
            "dbytes": int(self.dbytes),
            "rate": float(total_bytes / dur),
            "proto": self.proto,
            "service": _service_name(service_port),
            "state": self.state(),
            "sttl": float(self.sttl_sum / self.sttl_n) if self.sttl_n else 0.0,
            "dttl": float(self.dttl_sum / self.dttl_n) if self.dttl_n else 0.0,
            "flow_id": self.flow_id(),
            "local_ip": self.local_ip,
            "local_port": self.local_port,
            "remote_ip": self.remote_ip,
            "remote_port": self.remote_port,
        }

    def _best_service_port(self) -> int:
        # Heuristic: for inbound flows, local port is more likely the "service".
        if 1 <= self.local_port <= 1023 and self.remote_port >= 1024:
            return self.local_port
        return self.remote_port

    def flow_id(self) -> str:
        return f"{self.proto}:{self.local_ip}:{self.local_port}->{self.remote_ip}:{self.remote_port}"


class PcapFlowMonitor:
    def __init__(self, iface: str | None = None) -> None:
        self.iface = iface
        self.local_ips = get_local_ips()
        self._lock = threading.Lock()
        self._flows: dict[tuple[str, int, str, int, str], FlowStats] = {}
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._sniff_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def snapshot_features(self, max_flows: int = 200) -> pd.DataFrame:
        with self._lock:
            flows = list(self._flows.values())

        # Pick most "active" flows so the model focuses on useful signal.
        flows.sort(key=lambda f: (f.sbytes + f.dbytes, f.spkts + f.dpkts), reverse=True)
        rows = [flow.to_feature_row() for flow in flows[:max_flows]]
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)

    def cleanup_old(self, idle_seconds: float = 60.0) -> None:
        cutoff = time.time() - idle_seconds
        with self._lock:
            stale_keys = [key for key, flow in self._flows.items() if flow.last_ts < cutoff]
            for key in stale_keys:
                self._flows.pop(key, None)

    def _sniff_loop(self) -> None:
        try:
            from scapy.all import IP, IPv6, TCP, UDP, sniff  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "Scapy is not available. Install it with `pip install scapy` and ensure Npcap is installed."
            ) from exc

        def handle(pkt) -> None:
            if self._stop.is_set():
                return

            proto = None
            src_ip = None
            dst_ip = None
            ttl = None

            if IP in pkt:
                ip = pkt[IP]
                src_ip = str(ip.src)
                dst_ip = str(ip.dst)
                ttl = int(getattr(ip, "ttl", 0)) if getattr(ip, "ttl", None) is not None else None
            elif IPv6 in pkt:
                ip6 = pkt[IPv6]
                src_ip = str(ip6.src).split("%")[0]
                dst_ip = str(ip6.dst).split("%")[0]
                ttl = int(getattr(ip6, "hlim", 0)) if getattr(ip6, "hlim", None) is not None else None
            else:
                return

            if TCP in pkt:
                proto = "tcp"
                l4 = pkt[TCP]
                sport = int(l4.sport)
                dport = int(l4.dport)
                flags = int(l4.flags)
                syn = bool(flags & 0x02)
                ack = bool(flags & 0x10)
                fin = bool(flags & 0x01)
                rst = bool(flags & 0x04)
            elif UDP in pkt:
                proto = "udp"
                l4 = pkt[UDP]
                sport = int(l4.sport)
                dport = int(l4.dport)
                syn = ack = fin = rst = False
            else:
                return

            if src_ip is None or dst_ip is None:
                return

            outgoing = src_ip in self.local_ips
            if outgoing:
                local_ip, local_port = src_ip, sport
                remote_ip, remote_port = dst_ip, dport
            else:
                local_ip, local_port = dst_ip, dport
                remote_ip, remote_port = src_ip, sport

            key = (local_ip, local_port, remote_ip, remote_port, proto)
            now = time.time()
            size = int(len(pkt))

            with self._lock:
                flow = self._flows.get(key)
                if flow is None:
                    flow = FlowStats(
                        local_ip=local_ip,
                        local_port=local_port,
                        remote_ip=remote_ip,
                        remote_port=remote_port,
                        proto=proto,
                        start_ts=now,
                        last_ts=now,
                    )
                    self._flows[key] = flow

                flow.update_directional(outgoing=outgoing, size=size, ttl=ttl)
                if proto == "tcp":
                    flow.update_tcp_flags(syn=syn, ack=ack, fin=fin, rst=rst, outgoing=outgoing)

        # Packet capture can require admin; if Npcap is missing, sniff will error.
        sniff(
            iface=self.iface,
            prn=handle,
            store=False,
            filter="ip or ip6",
            stop_filter=lambda _: self._stop.is_set(),
        )


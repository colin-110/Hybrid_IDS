from __future__ import annotations

import argparse
import socket
import threading
import time
import urllib.request


def http_burst(url: str, requests: int, concurrency: int, timeout: float) -> None:
    lock = threading.Lock()
    remaining = requests

    def worker() -> None:
        nonlocal remaining
        while True:
            with lock:
                if remaining <= 0:
                    return
                remaining -= 1
            try:
                with urllib.request.urlopen(url, timeout=timeout) as response:
                    response.read(256)
            except Exception:
                pass

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, concurrency))]
    start = time.time()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.time() - start
    print(f"HTTP burst done: {requests} requests in {elapsed:.2f}s")


def tcp_port_scan(host: str, ports: str, timeout: float) -> None:
    def parse_ports(spec: str) -> list[int]:
        result: list[int] = []
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                start_s, end_s = part.split("-", 1)
                start_p = int(start_s)
                end_p = int(end_s)
                result.extend(list(range(min(start_p, end_p), max(start_p, end_p) + 1)))
            else:
                result.append(int(part))
        return sorted(set(port for port in result if 1 <= port <= 65535))

    port_list = parse_ports(ports)
    start = time.time()
    open_count = 0
    for port in port_list:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(timeout)
                rc = sock.connect_ex((host, port))
                if rc == 0:
                    open_count += 1
        except Exception:
            pass
    elapsed = time.time() - start
    print(f"TCP scan done: {len(port_list)} ports in {elapsed:.2f}s (open={open_count})")


def udp_burst(host: str, port: int, packets: int, size: int, delay_ms: int) -> None:
    payload = b"x" * max(1, min(size, 65507))
    start = time.time()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for _ in range(max(1, packets)):
            try:
                sock.sendto(payload, (host, port))
            except Exception:
                pass
            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)
    elapsed = time.time() - start
    print(f"UDP burst done: {packets} packets in {elapsed:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate traffic to test Hybrid IDS anomaly detection.")
    sub = parser.add_subparsers(dest="mode", required=True)

    http = sub.add_parser("http-burst", help="Generate lots of HTTP(S) requests quickly.")
    http.add_argument("--url", default="https://example.com", help="Target URL.")
    http.add_argument("--requests", type=int, default=800, help="Total request count.")
    http.add_argument("--concurrency", type=int, default=40, help="Parallel workers.")
    http.add_argument("--timeout", type=float, default=4.0, help="Per-request timeout seconds.")

    scan = sub.add_parser("tcp-scan", help="Basic TCP connect scan (safe, no payload).")
    scan.add_argument("--host", default="127.0.0.1", help="Target host.")
    scan.add_argument("--ports", default="1-2048", help="Port spec: '1-2048' or '22,80,443'.")
    scan.add_argument("--timeout", type=float, default=0.02, help="Socket timeout seconds.")

    udp = sub.add_parser("udp-burst", help="Send UDP packets quickly.")
    udp.add_argument("--host", default="127.0.0.1", help="Target host.")
    udp.add_argument("--port", type=int, default=53, help="Target port.")
    udp.add_argument("--packets", type=int, default=2000, help="Packet count.")
    udp.add_argument("--size", type=int, default=512, help="Payload size bytes.")
    udp.add_argument("--delay-ms", type=int, default=0, help="Delay between packets.")

    args = parser.parse_args()
    if args.mode == "http-burst":
        http_burst(args.url, args.requests, args.concurrency, args.timeout)
    elif args.mode == "tcp-scan":
        tcp_port_scan(args.host, args.ports, args.timeout)
    elif args.mode == "udp-burst":
        udp_burst(args.host, args.port, args.packets, args.size, args.delay_ms)


if __name__ == "__main__":
    main()


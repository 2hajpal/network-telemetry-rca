"""Container-local UDP traffic and timestamped observations, standard library only."""

import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time


def emit(stream, **row):
    row["recorded_utc_ns"] = time.time_ns()
    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    stream.flush()


def wait_until(deadline):
    while time.monotonic() < deadline:
        time.sleep(max(0, min(0.05, deadline - time.monotonic())))


def run(mode, cfg, output):
    start = cfg["start_monotonic_ns"] / 1e9
    end = start + len(cfg["requested_bps"])
    with open(output, "w") as stream:
        if mode == "receiver":
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.bind(("0.0.0.0", cfg["port"]))
            s.settimeout(0.2)
            Path(output + ".ready").write_text("ready")
            while time.monotonic() < end + 5:
                try:
                    data, _ = s.recvfrom(65535)
                except socket.timeout:
                    continue
                received = time.monotonic_ns()
                if len(data) >= 16:
                    seq, sent = struct.unpack("!QQ", data[:16])
                    emit(
                        stream,
                        seq=seq,
                        sent_ns=sent,
                        received_ns=received,
                        bytes=len(data),
                    )
        elif mode == "sender":
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            wait_until(start)
            seq = 0
            next_send = start
            last_read = 0
            limit = None
            while time.monotonic() < end:
                current = time.monotonic()
                offset = int(current - start)
                if current - last_read >= 0.1:
                    try:
                        limit = json.loads(
                            Path("/tmp/ndt-rate-limit.json").read_text()
                        ).get("max_bps")
                    except FileNotFoundError:
                        limit = None
                    last_read = current
                demand = cfg["requested_bps"][
                    min(offset, len(cfg["requested_bps"]) - 1)
                ]
                rate = min(demand, limit) if limit else demand
                stamp = time.monotonic_ns()
                data = struct.pack("!QQ", seq, stamp) + b"x" * (
                    cfg["payload_bytes"] - 16
                )
                try:
                    size = s.sendto(data, (cfg["destination_ip"], cfg["port"]))
                    emit(
                        stream,
                        seq=seq,
                        sent_ns=stamp,
                        bytes=size,
                        requested_bps=demand,
                        target_bps=rate,
                    )
                except OSError as e:
                    emit(
                        stream,
                        seq=seq,
                        sent_ns=stamp,
                        error=repr(e),
                        requested_bps=demand,
                        target_bps=rate,
                    )
                seq += 1
                next_send = max(
                    next_send + cfg["payload_bytes"] * 8 / rate, time.monotonic()
                )
                wait_until(min(next_send, end))
        elif mode in {"router", "proxy"}:
            commands = {"link": ["ip", "-j", "link", "show"]}
            if mode == "router":
                commands.update(
                    bfd=["vtysh", "-c", "show bfd peers json"],
                    isis=["vtysh", "-c", "show isis neighbor"],
                    route=["ip", "-j", "route", "get", cfg["destination_ip"]],
                )
            wait_until(start)
            while time.monotonic() < end:
                began = time.monotonic()
                row = {"begin_ns": time.monotonic_ns()}
                for key, command in commands.items():
                    a = time.monotonic_ns()
                    try:
                        p = subprocess.run(
                            command, capture_output=True, text=True, timeout=2
                        )
                        row[key] = {
                            "begin_ns": a,
                            "end_ns": time.monotonic_ns(),
                            "code": p.returncode,
                            "out": p.stdout,
                            "err": p.stderr,
                        }
                    except Exception as e:
                        row[key] = {
                            "begin_ns": a,
                            "end_ns": time.monotonic_ns(),
                            "error": repr(e),
                        }
                emit(stream, **row)
                time.sleep(max(0, 0.1 - (time.monotonic() - began)))
        else:
            raise ValueError(mode)


if __name__ == "__main__":
    run(sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), sys.argv[3])

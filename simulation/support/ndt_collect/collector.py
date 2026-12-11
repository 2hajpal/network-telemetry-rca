"""Bounded node-level polling. Attaches to a session; never owns its lifecycle."""

from __future__ import annotations

import json
import os
import hashlib
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

from . import SCHEMA_VERSION
from .data import Writer, clock, export_schemas, save, stamp, utc
from .deltas import PortTracker
from .models import (
    ControlSample,
    Manifest,
    NodeSample,
    ProbeSample,
    RoundSample,
    TrafficSample,
)
from .topology import from_session, index_ports

PORT_COMMAND = "readlink /proc/self/ns/net && ip -j -s link show"
ADJ_MARKER = "__NDT_ADJACENCIES__"
ADDR_MARKER = "__NDT_ADDRESSES__"
STATUS_MARKER = "__NDT_ADJACENCY_STATUS__"


@dataclass(frozen=True)
class Config:
    interval: float = 1.0
    control_interval: float = 5.0
    probe_interval: float = 10.0
    workers: int = 6
    command_timeout: float = 4.0
    include_hosts: bool = False
    probe_source: str | None = None
    probe_destination: str | None = None

    def __post_init__(self):
        if self.interval <= 0 or self.command_timeout <= 0 or self.workers < 1:
            raise ValueError("interval, command_timeout and workers must be positive")
        if self.control_interval < 0 or self.probe_interval < 0:
            raise ValueError(
                "Optional polling periods must be nonnegative; zero disables them"
            )
        if bool(self.probe_source) != bool(self.probe_destination):
            raise ValueError("Specify both probe endpoints or neither")


def parse_port_output(raw):
    if "[TIMEOUT]" in raw:
        raise TimeoutError(raw)
    namespace, separator, data = raw.strip().partition("\n")
    if not separator or not re.fullmatch(r"net:\[\d+\]", namespace):
        raise ValueError("Missing network namespace identity: " + raw[:200])
    links = json.loads(data)
    if not isinstance(links, list) or not links:
        raise ValueError("ip link output must be a nonempty array")
    names = [link["ifname"] for link in links]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate interface names in one snapshot")
    return namespace, links


def parse_control(raw, igp):
    if "[TIMEOUT]" in raw:
        raise TimeoutError(raw)
    route_and_addresses, adjacency_text = raw.split(ADJ_MARKER, 1)
    route_text, address_text = route_and_addresses.split(ADDR_MARKER, 1)
    neighbors_text, exit_code = adjacency_text.rsplit(STATUS_MARKER, 1)
    routes = json.loads(route_text.strip())
    addresses = json.loads(address_text.strip())
    if not isinstance(routes, list) or not isinstance(addresses, list):
        raise ValueError("Route/address output is not an array")
    if exit_code.strip() != "0":
        raise RuntimeError("vtysh failed: " + neighbors_text[-300:])
    neighbors = None
    if igp == "isis":
        neighbors = []
        for line in neighbors_text.splitlines():
            tokens = line.split()
            if (
                len(tokens) >= 5
                and tokens[2] in {"1", "2", "1/2"}
                and tokens[3] in {"Up", "Down", "Init"}
            ):
                neighbors.append(
                    {
                        "peer_system_id": tokens[0],
                        "interface": tokens[1],
                        "level": tokens[2],
                        "state": tokens[3],
                        "holdtime_seconds": int(tokens[4])
                        if tokens[4].isdigit()
                        else None,
                    }
                )
        if not neighbors_text.strip():
            raise ValueError("Empty IS-IS neighbor output")
    return routes, addresses, neighbors, neighbors_text.strip()


def next_round(deadline_ns, end_ns, period_ns):
    """Skip expired deadlines; never issue a burst of catch-up reads."""
    target = deadline_ns + period_ns
    skipped = max(0, (end_ns - target) // period_ns + 1) if end_ns >= target else 0
    return target + skipped * period_ns, skipped


class Collector:
    def __init__(self, runtime, meta, output: Path, config: Config):
        self.runtime, self.meta, self.root, self.config = (
            runtime,
            meta,
            Path(output),
            config,
        )
        self.root.mkdir(parents=True, exist_ok=False)
        self.run_id = self.root.name + "-" + uuid4().hex[:8]
        self.graph = from_session(runtime, meta)
        self.port_index = index_ports(self.graph)
        self.nodes = {n["name"]: n for n in self.graph["nodes"]}
        self.selected = sorted(
            name
            for name, n in self.nodes.items()
            if n["role"] == "router" or (config.include_hosts and n["role"] == "host")
        )
        if not self.selected:
            raise ValueError("No collection targets")
        self.routers = [n for n in self.selected if self.nodes[n]["role"] == "router"]
        self.tracker = PortTracker(self.port_index)
        self.writer = Writer(self.root)
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.threads = []
        self.issues = []
        self.pool = ThreadPoolExecutor(
            max_workers=config.workers, thread_name_prefix="ndt-node"
        )
        self.probe_ip = None
        if config.probe_source:
            for name in [config.probe_source, config.probe_destination]:
                if name not in self.nodes:
                    raise ValueError("Unknown probe endpoint: " + name)
            ips = [
                p["address"].split("/")[0]
                for p in self.graph["ports"]
                if p["node_name"] == config.probe_destination and p.get("address")
            ]
            if len(ips) != 1:
                raise ValueError(
                    "Probe destination must have one declared data-plane address"
                )
            self.probe_ip = ips[0]
        commit = subprocess.check_output(
            ["git", "-C", str(Path(os.environ["NIKA_SOURCE"])), "rev-parse", "HEAD"], text=True
        ).strip()
        digest = hashlib.sha256()
        for path in sorted(Path(__file__).parent.glob("*.py")):
            digest.update(path.name.encode() + b"\0" + path.read_bytes())
        self.manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "session_id": meta["session_id"],
            "topology_id": self.graph["topology_id"],
            "scenario": meta["scenario_name"],
            "backend": meta["backend"],
            "nika_commit": commit,
            "config": asdict(config),
            "selected_nodes": self.selected,
            "collector_source_sha256": digest.hexdigest(),
            "created_utc": utc(),
            "status": "prepared",
            "semantics": {
                "port_scope": "all discovered non-loopback interfaces; absent declared interfaces retained as missing",
                "timestamps": "controller UTC start/end brackets; midpoint estimate, not atomic across nodes",
                "rates": "8 * cumulative-byte difference / actual monotonic-midpoint difference; bits/second",
                "gaps": "null on read failure/absent interface; first recovery interval has null deltas",
                "counter_epoch": "increments on namespace/ifindex/MAC change or observed counter decrease",
                "identity_metadata": "namespace, ifindex, MAC and epochs are measurement bookkeeping; not proposed GNN features",
                "scheduling": "bounded concurrent reads per node; expired rounds are recorded and skipped",
                "labels": "separate annotations; no root cause or fault phase in observation records",
                "capacity": "not inferred from XML or offered traffic; utilization is not fabricated",
                "scope": "NIKA ISP point-to-point inventories; no larger topology has been validated yet",
            },
        }
        save(self.root / "topology.json", self.graph)
        save(self.root / "manifest.json", Manifest(**self.manifest))
        export_schemas(self.root)

    def base(self, node, kind, seq, timing, status="ok", error=None):
        return dict(
            run_id=self.run_id,
            session_id=self.meta["session_id"],
            topology_id=self.graph["topology_id"],
            sample_id=f"{kind}/{seq}/{node}",
            round_seq=seq,
            node_id="node/" + node,
            node_name=node,
            timing=timing,
            status=status,
            error=error,
        )

    def read_ports(self, node, seq):
        start, raw = clock(), ""
        namespace = links = error = None
        try:
            raw = self.runtime.exec(
                node, PORT_COMMAND, timeout=self.config.command_timeout
            )
            namespace, links = parse_port_output(raw)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        return NodeSample(
            **self.base(
                node,
                "ports",
                seq,
                stamp(start, clock()),
                "error" if error else "ok",
                error,
            ),
            command=PORT_COMMAND,
            namespace=namespace,
            links=links,
            raw_output=raw,
        )

    def read_control(self, node, seq):
        igp = self.graph["igp"]
        adj_command = (
            "vtysh -c 'show isis neighbor'"
            if igp == "isis"
            else "vtysh -c 'show ip ospf neighbor'"
        )
        command = (
            f"ip -j route show; echo {ADDR_MARKER}; ip -j addr show; echo {ADJ_MARKER}; {adj_command}; "
            f"ndt_adj_rc=$?; echo {STATUS_MARKER}$ndt_adj_rc"
        )
        start, raw = clock(), ""
        routes = addresses = neighbors = neighbor_output = error = None
        try:
            raw = self.runtime.exec(node, command, timeout=self.config.command_timeout)
            routes, addresses, neighbors, neighbor_output = parse_control(raw, igp)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        return ControlSample(
            **self.base(
                node,
                "control",
                seq,
                stamp(start, clock()),
                "error" if error else "ok",
                error,
            ),
            command=command,
            igp=igp,
            routes=routes,
            addresses=addresses,
            neighbors=neighbors,
            neighbor_output=neighbor_output,
            raw_output=raw,
        )

    def read_probe(self, node, seq):
        from nika.service.pingmesh.parser import parse_ping_output

        command = f"ping -n -q -c 3 -i 1 -W 2 {self.probe_ip}"
        start, raw = clock(), ""
        stats = error = None
        try:
            raw = self.runtime.exec(node, command, timeout=10)
            if "[TIMEOUT]" in raw:
                raise TimeoutError(raw)
            stats = parse_ping_output(raw)
            if stats.get("tx") is None:
                raise ValueError("Ping did not return a parseable transmitted count")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        return ProbeSample(
            **self.base(
                node,
                "probe",
                seq,
                stamp(start, clock()),
                "error" if error else "ok",
                error,
            ),
            command=command,
            destination_node_id="node/" + self.config.probe_destination,
            destination_ip=self.probe_ip,
            stats=stats,
            raw_output=raw,
        )

    def _round(self, kind, seq):
        if kind == "ports":
            names, reader, filename = self.selected, self.read_ports, "node_samples"
        elif kind == "control":
            names, reader, filename = self.routers, self.read_control, "control"
        else:
            names, reader, filename = (
                [self.config.probe_source],
                self.read_probe,
                "probes",
            )
        futures = [self.pool.submit(reader, name, seq) for name in names]
        errors = 0
        for future in as_completed(futures):
            row = future.result()
            errors += row.status != "ok"
            self.writer.append(f"observations/{filename}.jsonl", row)
            if kind == "ports":
                for port in self.tracker.process(row):
                    self.writer.append("observations/ports.jsonl", port)
        return len(names), errors

    def _loop(self, kind, period):
        deadline = time.monotonic_ns()
        period_ns = int(period * 1e9)
        seq = 0
        try:
            while not self.stop_event.wait(
                max(0, (deadline - time.monotonic_ns()) / 1e9)
            ):
                start = clock()
                count, errors = self._round(kind, seq)
                end = clock()
                next_deadline, skipped = next_round(deadline, end[1], period_ns)
                row = RoundSample(
                    run_id=self.run_id,
                    kind=kind,
                    round_seq=seq,
                    scheduled_start_utc=utc(start[0] + deadline - start[1]),
                    actual_start_utc=utc(start[0]),
                    actual_end_utc=utc(end[0]),
                    period_seconds=period,
                    duration_seconds=(end[1] - start[1]) / 1e9,
                    start_lateness_seconds=max(0, (start[1] - deadline) / 1e9),
                    skipped_periods_after=skipped,
                    node_count=count,
                    error_count=errors,
                )
                self.writer.append("observations/rounds.jsonl", row)
                if kind == "ports":
                    self.ready.set()
                deadline, seq = next_deadline, seq + 1 + skipped
        except BaseException as exc:
            self.issues.append(
                {"kind": kind, "timestamp_utc": utc(), "error": repr(exc)}
            )
            self.stop_event.set()
            self.ready.set()

    def start(self):
        if self.threads:
            raise RuntimeError("Collector cannot be started twice")
        self.manifest.update(status="running", start_utc=utc())
        save(self.root / "manifest.json", Manifest(**self.manifest))
        periods = [("ports", self.config.interval)]
        if self.config.control_interval and self.routers:
            periods.append(("control", self.config.control_interval))
        if self.probe_ip and self.config.probe_interval:
            periods.append(("probe", self.config.probe_interval))
        for kind, period in periods:
            thread = threading.Thread(
                target=self._loop, args=(kind, period), name="ndt-" + kind
            )
            self.threads.append(thread)
            thread.start()
        if not self.ready.wait(
            max(30, len(self.selected) * self.config.command_timeout)
        ):
            raise TimeoutError("First port round did not finish")
        if self.issues:
            raise RuntimeError(self.issues)

    def add_traffic(self, record: TrafficSample):
        if (
            record.run_id != self.run_id
            or record.topology_id != self.graph["topology_id"]
        ):
            raise ValueError("Traffic record belongs to another run")
        self.writer.append("observations/traffic.jsonl", record)

    def stop(self):
        self.stop_event.set()
        for thread in self.threads:
            thread.join()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.writer.close()
        self.manifest.update(
            status="failed" if self.issues else "stopped",
            end_utc=utc(),
            issues=self.issues,
        )
        save(self.root / "manifest.json", Manifest(**self.manifest))
        if self.issues:
            raise RuntimeError(self.issues)

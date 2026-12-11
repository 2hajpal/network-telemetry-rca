"""Read immutable observations, graph indices and source-line provenance."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .clock import ClockMap


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def write_rows(path: Path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


@dataclass(frozen=True)
class Record:
    kind: str
    line: int
    row: dict

    @property
    def key(self):
        return self.kind, self.row["sample_id"]


class Dataset:
    def __init__(self, root: Path, margin_ns: int = 1_000_000):
        self.root = Path(root).resolve()
        self.manifest = read_json(self.root / "manifest.json")
        self.graph = read_json(self.root / "topology.json")
        if self.manifest["schema_version"] != "1.0.0":
            raise ValueError("Unsupported collector schema version")
        if self.graph["topology_id"] != self.manifest["topology_id"]:
            raise ValueError("Manifest/graph topology ID mismatch")
        self.records = {}
        self.paths = {"manifest.json", "topology.json"}
        for kind in ("node_samples", "ports", "control", "probes", "traffic"):
            relative = "observations/" + kind + ".jsonl"
            path = self.root / relative
            values, seen = [], set()
            if path.exists():
                self.paths.add(relative)
                with path.open() as stream:
                    for line, text in enumerate(stream, 1):
                        if not text.strip():
                            continue
                        row = json.loads(text)
                        if (
                            row["run_id"] != self.manifest["run_id"]
                            or row["topology_id"] != self.graph["topology_id"]
                        ):
                            raise ValueError(
                                "Observation belongs to a different run/topology"
                            )
                        if row["sample_id"] in seen:
                            raise ValueError(
                                "Duplicate observation ID: " + row["sample_id"]
                            )
                        seen.add(row["sample_id"])
                        values.append(Record(kind, line, row))
            self.records[kind] = values
        if not self.records["ports"]:
            raise ValueError("No port observations")
        timings = [
            r.row["timing"]
            for kind in ("node_samples", "ports", "control", "probes")
            for r in self.records[kind]
        ]
        self.clock = ClockMap(timings, margin_ns)
        self.origin_ns = min(t["start_monotonic_ns"] for t in timings)
        self.last_ns = max(t["end_monotonic_ns"] for t in timings)
        self.nodes = sorted(self.graph["nodes"], key=lambda n: n["node_id"])
        self.edges = sorted(self.graph["directed_edges"], key=lambda e: e["edge_id"])
        self.links = sorted(self.graph["links"], key=lambda link: link["link_id"])
        self.node_index = {node["node_id"]: i for i, node in enumerate(self.nodes)}
        self.edge_index = {edge["edge_id"]: i for i, edge in enumerate(self.edges)}
        self.link_index = {link["link_id"]: i for i, link in enumerate(self.links)}
        self.port_map = {port["port_id"]: port for port in self.graph["ports"]}
        self.port_records = {r.row["sample_id"]: r for r in self.records["ports"]}
        for edge in self.edges:
            if (
                edge["source_node_id"] not in self.node_index
                or edge["target_node_id"] not in self.node_index
            ):
                raise ValueError("Graph edge has unknown nodes")
            if (
                edge["tx_port_id"] not in self.port_map
                or edge["rx_port_id"] not in self.port_map
            ):
                raise ValueError("Graph edge has unknown ports")
            if edge["link_id"] not in self.link_index:
                raise ValueError("Graph edge has unknown link")

    def hashes(self, include_labels=True):
        paths = set(self.paths)
        if include_labels:
            paths |= {
                str(path.relative_to(self.root))
                for path in (self.root / "labels").glob("*.json*")
            }
        return {
            p: hashlib.sha256((self.root / p).read_bytes()).hexdigest()
            for p in sorted(paths)
        }


class Catalog:
    def __init__(self):
        self.rows = []

    def add(
        self,
        record: Record,
        interpretation: str,
        *,
        start_ns: int | None,
        end_ns: int | None,
        available_lower_ns: int | None,
        available_upper_ns: int | None,
        duration_seconds: float | None,
    ):
        index = len(self.rows)
        self.rows.append(
            {
                "source_index": index,
                "record_type": record.kind,
                "sample_id": record.row["sample_id"],
                "file": "observations/" + record.kind + ".jsonl",
                "line_number": record.line,
                "interpretation": interpretation,
                "support_start_monotonic_ns": start_ns,
                "support_end_monotonic_ns": end_ns,
                "available_lower_monotonic_ns": available_lower_ns,
                "available_upper_monotonic_ns": available_upper_ns,
                "duration_seconds": duration_seconds,
            }
        )
        return index

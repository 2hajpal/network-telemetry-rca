"""Feature-only causal alignment. This module never reads labels or events."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .clock import NS
from .source import Catalog, Dataset, Record


EDGE_FEATURES = [
    ("sender_tx_bps", "bit/s"),
    ("receiver_rx_bps", "bit/s"),
    ("sender_tx_pps", "packet/s"),
    ("receiver_rx_pps", "packet/s"),
    ("sender_tx_errors_per_second", "error/s"),
    ("receiver_rx_errors_per_second", "error/s"),
    ("sender_tx_dropped_per_second", "packet/s"),
    ("receiver_rx_dropped_per_second", "packet/s"),
    ("sender_admin_up", "boolean"),
    ("sender_oper_up", "boolean"),
    ("receiver_admin_up", "boolean"),
    ("receiver_oper_up", "boolean"),
    ("source_isis_adjacency_up", "boolean"),
]
NODE_FEATURES = [
    ("route_count", "count"),
    ("isis_up_neighbor_count", "count"),
    ("ipv4_global_address_count", "count"),
]
PROBE_FEATURES = [
    ("tx", "packet"),
    ("rx", "packet"),
    ("loss_percent", "percent"),
    ("rtt_min_ms", "ms"),
    ("rtt_avg_ms", "ms"),
    ("rtt_max_ms", "ms"),
    ("rtt_mdev_ms", "ms"),
]
TRAFFIC_FEATURES = [
    ("offered_bps", "bit/s"),
    ("sent_bps", "bit/s"),
    ("received_bps", "bit/s"),
    ("receiver_loss_percent", "percent"),
    ("sender_duration_seconds", "s"),
    ("receiver_duration_seconds", "s"),
]
REASONS = {
    "valid": 0,
    "no_completed_observation": 1,
    "stale": 2,
    "read_error": 3,
    "interface_missing": 4,
    "invalid_counter_interval": 5,
    "field_unavailable": 6,
    "not_applicable": 7,
    "unbounded_clock_mapping": 8,
}


@dataclass(frozen=True)
class Config:
    step_seconds: float = 1.0
    port_ttl_seconds: float = 2.5
    control_ttl_seconds: float = 10.0
    probe_ttl_seconds: float = 15.0
    traffic_ttl_seconds: float = 30.0
    minimum_edge_coverage: float = 0.75
    rtt_threshold_ms: float = 100.0
    loss_threshold_percent: float = 0.0
    completed_flow_ratio_threshold: float = 0.8

    def __post_init__(self):
        values = [
            self.step_seconds,
            self.port_ttl_seconds,
            self.control_ttl_seconds,
            self.probe_ttl_seconds,
            self.traffic_ttl_seconds,
        ]
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("Step and TTLs must be finite and positive")
        if not 0 <= self.minimum_edge_coverage <= 1:
            raise ValueError("Minimum coverage must lie in [0, 1]")
        if not math.isfinite(self.rtt_threshold_ms) or self.rtt_threshold_ms <= 0:
            raise ValueError("RTT threshold must be finite and positive")
        if (
            not 0 <= self.loss_threshold_percent <= 100
            or not 0 <= self.completed_flow_ratio_threshold <= 1
        ):
            raise ValueError("Invalid symptom thresholds")


@dataclass
class Candidate:
    record: Record
    source_index: int
    available_ns: int
    available_lower_ns: int
    duration: float
    values: dict
    reason: str = "valid"


class AsOf:
    def __init__(self, candidates):
        self.values = sorted(
            candidates, key=lambda c: (c.available_ns, c.record.row["sample_id"])
        )
        self.times = [c.available_ns for c in self.values]

    def latest(self, cutoff_ns):
        index = bisect_right(self.times, int(cutoff_ns)) - 1
        return self.values[index] if index >= 0 else None


class Bank:
    def __init__(self, frames, entities, features):
        self.features = features
        shape = frames, entities, len(features)
        self.values = np.full(shape, np.nan, dtype=np.float32)
        self.mask = np.zeros(shape, dtype=bool)
        self.age = np.full(shape, np.nan, dtype=np.float32)
        self.span = np.full(shape, np.nan, dtype=np.float32)
        self.source = np.full(shape, -1, dtype=np.int32)
        self.reason = np.full(
            shape, REASONS["no_completed_observation"], dtype=np.uint8
        )

    def put(self, t, entity, feature, candidate, field, cutoff, ttl):
        key = t, entity, feature
        if candidate is None:
            return
        if candidate.available_ns > cutoff:
            raise AssertionError("Future observation selected")
        self.source[key] = candidate.source_index
        age = (int(cutoff) - candidate.available_lower_ns) / NS
        self.age[key], self.span[key] = age, candidate.duration
        reason = candidate.reason
        if age > ttl:
            reason = "stale"
        value = candidate.values.get(field)
        if reason == "valid" and value is None:
            reason = "field_unavailable"
        self.reason[key] = REASONS[reason]
        if reason != "valid":
            return
        if (
            not isinstance(value, (float, int, bool))
            or not math.isfinite(float(value))
            or value < 0
        ):
            raise ValueError(
                "Invalid numeric feature in " + candidate.record.row["sample_id"]
            )
        self.values[key] = value
        self.mask[key] = True

    def export(self, prefix):
        return {
            prefix + "_features": self.values,
            prefix + "_mask": self.mask,
            prefix + "_age_seconds": self.age,
            prefix + "_span_seconds": self.span,
        }


def observed_candidate(
    catalog: Catalog,
    record: Record,
    interpretation,
    values,
    *,
    start_ns=None,
    duration=None,
    reason=None,
):
    row, timing = record.row, record.row["timing"]
    start = int(timing["start_monotonic_ns"]) if start_ns is None else int(start_ns)
    end = int(timing["end_monotonic_ns"])
    seconds = (end - start) / NS if duration is None else duration
    if reason is None:
        reason = (
            "valid"
            if row["status"] == "ok"
            else ("interface_missing" if row["status"] == "missing" else "read_error")
        )
    source = catalog.add(
        record,
        interpretation,
        start_ns=start,
        end_ns=end,
        available_lower_ns=end,
        available_upper_ns=end,
        duration_seconds=seconds,
    )
    return Candidate(record, source, end, end, seconds, values, reason)


def counter_candidate(dataset, catalog, record):
    row = record.row
    values, reason, start, seconds = {}, None, None, None
    if row["status"] == "ok":
        reason = "invalid_counter_interval"
        if row["delta_status"] in {"ok", "partial_counters"}:
            prior = dataset.port_records.get(row["previous_sample_id"])
            if prior is None:
                raise ValueError(
                    "Missing previous port observation: "
                    + str(row["previous_sample_id"])
                )
            previous = prior.row
            if (
                previous["port_id"] != row["port_id"]
                or previous["counter_epoch"] != row["counter_epoch"]
            ):
                raise ValueError("Counter interval crosses port or epoch boundary")
            if (row["namespace"], row["ifindex"], row["mac"]) != (
                previous["namespace"],
                previous["ifindex"],
                previous["mac"],
            ):
                raise ValueError(
                    "Counter interval crosses an interface identity change"
                )
            if (
                previous["status"] != "ok"
                or not previous["counters"]
                or not row["counters"]
            ):
                raise ValueError("A valid interval contains a failed read")
            seconds = (
                row["timing"]["midpoint_monotonic_ns"]
                - previous["timing"]["midpoint_monotonic_ns"]
            ) / NS
            if seconds <= 0 or not math.isclose(
                seconds, row["delta_seconds"], abs_tol=1e-8
            ):
                raise ValueError("Invalid actual counter interval duration")
            start = previous["timing"]["start_monotonic_ns"]
            for direction in ("tx", "rx"):
                for name in ("bytes", "packets", "errors", "dropped"):
                    field = direction + "_" + name
                    a, b = previous["counters"].get(field), row["counters"].get(field)
                    if a is None or b is None:
                        value = None
                    else:
                        delta = b - a
                        if delta < 0 or delta != row["deltas"].get(field):
                            raise ValueError(
                                "Corrupt counter difference: " + row["sample_id"]
                            )
                        value = delta * (8 if name == "bytes" else 1) / seconds
                    target = direction + (
                        {"bytes": "_bps", "packets": "_pps"}.get(
                            name, "_" + name + "_per_second"
                        )
                    )
                    values[target] = value
                    if (
                        name == "bytes"
                        and value is not None
                        and not math.isclose(
                            value, row[direction + "_bps"], rel_tol=1e-8
                        )
                    ):
                        raise ValueError(
                            "Recorded bitrate does not match original counters"
                        )
            reason = "valid"
    return observed_candidate(
        catalog,
        record,
        "counter_interval_mean",
        values,
        start_ns=start,
        duration=seconds,
        reason=reason,
    )


def port_state_candidate(catalog, record):
    row = record.row
    oper = row.get("operstate")
    values = {
        "admin_up": row.get("admin_up"),
        "oper_up": 1
        if oper == "UP"
        else (0 if oper in {"DOWN", "LOWERLAYERDOWN"} else None),
    }
    return observed_candidate(catalog, record, "interface_state", values)


def control_candidate(catalog, record):
    row = record.row
    routes, neighbors, addresses = (
        row.get("routes"),
        row.get("neighbors"),
        row.get("addresses"),
    )
    values = {
        "route_count": len(routes) if routes is not None else None,
        "isis_up_neighbor_count": sum(n.get("state") == "Up" for n in neighbors)
        if neighbors is not None and row.get("igp") == "isis"
        else None,
        "ipv4_global_address_count": sum(
            a.get("family") == "inet" and a.get("scope") == "global"
            for interface in addresses
            for a in interface.get("addr_info", [])
        )
        if addresses is not None
        else None,
    }
    return observed_candidate(catalog, record, "routing_snapshot", values)


def flow_candidate(dataset, catalog, record):
    row = record.row
    start = dataset.clock.monotonic_bounds(row["start_utc"])
    end = dataset.clock.monotonic_bounds(row["end_utc"])
    duration = (
        ((end.upper - start.lower) / NS)
        if start.lower is not None and end.upper is not None
        else None
    )
    source = catalog.add(
        record,
        "completed_flow_summary",
        start_ns=start.lower,
        end_ns=end.upper,
        available_lower_ns=end.lower,
        available_upper_ns=end.upper,
        duration_seconds=duration,
    )
    if start.lower is None or end.upper is None or end.lower is None:
        return None
    if end.upper < start.lower:
        raise ValueError("Traffic timestamps are reversed")
    return Candidate(
        record,
        source,
        end.upper,
        end.lower,
        duration,
        {name: row.get(name) for name, _ in TRAFFIC_FEATURES},
    )


def grouped_index(records, key, transform):
    grouped = defaultdict(list)
    for record in sorted(records, key=lambda r: r.row["sample_id"]):
        candidate = transform(record)
        if candidate is not None:
            grouped[key(record)].append(candidate)
    return {key: AsOf(values) for key, values in grouped.items()}


def latest(index, key, cutoff):
    series = index.get(key)
    return series.latest(cutoff) if series is not None else None


def build_inputs(dataset: Dataset, config: Config):
    step = int(round(config.step_seconds * NS))
    if step < 1:
        raise ValueError("Frame step is below one nanosecond")
    count = (dataset.last_ns - dataset.origin_ns) // step
    if count < 1:
        raise ValueError("Source is shorter than one complete frame")
    starts = dataset.origin_ns + np.arange(count, dtype=np.int64) * step
    ends = starts + step
    catalog = Catalog()
    port_intervals = grouped_index(
        dataset.records["ports"],
        lambda r: r.row["port_id"],
        lambda r: counter_candidate(dataset, catalog, r),
    )
    port_states = grouped_index(
        dataset.records["ports"],
        lambda r: r.row["port_id"],
        lambda r: port_state_candidate(catalog, r),
    )
    controls = grouped_index(
        dataset.records["control"],
        lambda r: r.row["node_id"],
        lambda r: control_candidate(catalog, r),
    )
    probe_pairs = sorted(
        {
            (r.row["node_id"], r.row["destination_node_id"])
            for r in dataset.records["probes"]
        }
    )
    traffic_pairs = sorted(
        {
            (r.row["source_node_id"], r.row["destination_node_id"])
            for r in dataset.records["traffic"]
        }
    )
    probes = grouped_index(
        dataset.records["probes"],
        lambda r: (r.row["node_id"], r.row["destination_node_id"]),
        lambda r: observed_candidate(
            catalog, r, "completed_ping", r.row.get("stats") or {}
        ),
    )
    flows = grouped_index(
        dataset.records["traffic"],
        lambda r: (r.row["source_node_id"], r.row["destination_node_id"]),
        lambda r: flow_candidate(dataset, catalog, r),
    )
    edge_bank = Bank(count, len(dataset.edges), EDGE_FEATURES)
    node_bank = Bank(count, len(dataset.nodes), NODE_FEATURES)
    probe_bank = Bank(count, len(probe_pairs), PROBE_FEATURES)
    flow_bank = Bank(count, len(traffic_pairs), TRAFFIC_FEATURES)
    for t, cutoff in enumerate(ends):
        for e, edge in enumerate(dataset.edges):
            sender = latest(port_intervals, edge["tx_port_id"], cutoff)
            receiver = latest(port_intervals, edge["rx_port_id"], cutoff)
            for f, (name, _) in enumerate(EDGE_FEATURES[:8]):
                source = sender if name.startswith("sender_") else receiver
                edge_bank.put(
                    t,
                    e,
                    f,
                    source,
                    name.split("_", 1)[1],
                    cutoff,
                    config.port_ttl_seconds,
                )
            for port, offset in ((edge["tx_port_id"], 8), (edge["rx_port_id"], 10)):
                source = latest(port_states, port, cutoff)
                for j, field in enumerate(("admin_up", "oper_up")):
                    edge_bank.put(
                        t, e, offset + j, source, field, cutoff, config.port_ttl_seconds
                    )
            source = latest(controls, edge["source_node_id"], cutoff)
            source_role = dataset.nodes[dataset.node_index[edge["source_node_id"]]][
                "role"
            ]
            target_role = dataset.nodes[dataset.node_index[edge["target_node_id"]]][
                "role"
            ]
            if source_role != "router" or target_role != "router":
                edge_bank.reason[t, e, 12] = REASONS["not_applicable"]
            elif source is not None:
                neighbors = source.record.row.get("neighbors")
                value = None
                if neighbors is not None and source.record.row.get("igp") == "isis":
                    iface = dataset.port_map[edge["tx_port_id"]]["ifname"]
                    value = int(
                        any(
                            n.get("interface") == iface and n.get("state") == "Up"
                            for n in neighbors
                        )
                    )
                candidate = Candidate(
                    source.record,
                    source.source_index,
                    source.available_ns,
                    source.available_lower_ns,
                    source.duration,
                    {"adjacency": value},
                    source.reason,
                )
                edge_bank.put(
                    t, e, 12, candidate, "adjacency", cutoff, config.control_ttl_seconds
                )
        for n, node in enumerate(dataset.nodes):
            source = latest(controls, node["node_id"], cutoff)
            for f, (name, _) in enumerate(NODE_FEATURES):
                node_bank.put(t, n, f, source, name, cutoff, config.control_ttl_seconds)
        for p, pair in enumerate(probe_pairs):
            source = latest(probes, pair, cutoff)
            for f, (name, _) in enumerate(PROBE_FEATURES):
                probe_bank.put(t, p, f, source, name, cutoff, config.probe_ttl_seconds)
        for p, pair in enumerate(traffic_pairs):
            source = latest(flows, pair, cutoff)
            for f, (name, _) in enumerate(TRAFFIC_FEATURES):
                flow_bank.put(t, p, f, source, name, cutoff, config.traffic_ttl_seconds)
    arrays = {
        "frame_start_monotonic_ns": starts,
        "frame_end_monotonic_ns": ends,
        "relative_cutoff_seconds": (ends - dataset.origin_ns) / NS,
        "edge_index": np.array(
            [
                [dataset.node_index[e[k]] for e in dataset.edges]
                for k in ("source_node_id", "target_node_id")
            ],
            dtype=np.int64,
        ),
        "edge_to_link_index": np.array(
            [dataset.link_index[e["link_id"]] for e in dataset.edges], dtype=np.int64
        ),
        "node_static_features": np.array(
            [
                [int(n["role"] == "router"), int(n["role"] == "host")]
                for n in dataset.nodes
            ],
            dtype=np.float32,
        ),
        "edge_static_features": np.array(
            [
                [
                    int(
                        dataset.links[dataset.link_index[e["link_id"]]]["kind"] == "isp"
                    ),
                    int(
                        dataset.links[dataset.link_index[e["link_id"]]]["kind"]
                        == "access"
                    ),
                ]
                for e in dataset.edges
            ],
            dtype=np.float32,
        ),
    }
    for name, bank in (
        ("edge", edge_bank),
        ("node", node_bank),
        ("probe", probe_bank),
        ("historical_traffic", flow_bank),
    ):
        arrays.update(bank.export(name))
    for name, pairs in (("probe", probe_pairs), ("traffic", traffic_pairs)):
        arrays[name + "_pair_index"] = np.array(
            [[dataset.node_index[p[i]] for p in pairs] for i in (0, 1)], dtype=np.int64
        )
    banks = {
        "edge": edge_bank,
        "node": node_bank,
        "probe": probe_bank,
        "historical_traffic": flow_bank,
    }
    references = {}
    for name, bank in banks.items():
        references[name + "_source_index"] = bank.source
        references[name + "_invalid_reason"] = bank.reason
    definitions = {
        "edge": EDGE_FEATURES,
        "node": NODE_FEATURES,
        "probe": PROBE_FEATURES,
        "historical_traffic": TRAFFIC_FEATURES,
        "node_static": [("is_router", "boolean"), ("is_host", "boolean")],
        "edge_static": [("is_isp_link", "boolean"), ("is_access_link", "boolean")],
    }
    mapping = {
        "node_ids": [n["node_id"] for n in dataset.nodes],
        "edge_ids": [e["edge_id"] for e in dataset.edges],
        "link_ids": [link["link_id"] for link in dataset.links],
        "probe_pairs": [list(pair) for pair in probe_pairs],
        "traffic_pairs": [list(pair) for pair in traffic_pairs],
    }
    return arrays, references, catalog, definitions, mapping

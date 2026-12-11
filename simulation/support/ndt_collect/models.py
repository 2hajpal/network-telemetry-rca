"""On-disk contracts. All counters are cumulative; missing values stay null."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from . import SCHEMA_VERSION


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class GraphNode(Model):
    node_id: str
    name: str
    role: str
    capabilities: list[str]
    service_type: str | None
    reachability_target: bool


class GraphPort(Model):
    port_id: str
    node_id: str
    node_name: str
    ifname: str
    link_id: str
    address: str | None
    peer_port_id: str
    outgoing_edge_id: str


class GraphLink(Model):
    link_id: str
    source_link_id: str
    kind: Literal["isp", "access"]
    endpoints: list[str] = Field(min_length=2, max_length=2)
    metric: int | None
    enforced_capacity_bps: float | None


class GraphEdge(Model):
    edge_id: str
    link_id: str
    source_node_id: str
    target_node_id: str
    tx_port_id: str
    rx_port_id: str


class Topology(Model):
    schema_version: str = SCHEMA_VERSION
    scenario: str
    topology_name: str | None
    igp: str | None
    nodes: list[GraphNode]
    links: list[GraphLink]
    ports: list[GraphPort]
    directed_edges: list[GraphEdge]
    topology_id: str


class Manifest(Model):
    schema_version: str = SCHEMA_VERSION
    run_id: str
    session_id: str
    topology_id: str
    scenario: str
    backend: str
    nika_commit: str
    collector_source_sha256: str | None = None
    config: dict[str, Any]
    selected_nodes: list[str]
    created_utc: str
    status: Literal["prepared", "running", "stopped", "failed"]
    semantics: dict[str, str]
    start_utc: str | None = None
    end_utc: str | None = None
    issues: list[dict[str, Any]] = Field(default_factory=list)


class Event(Model):
    schema_version: str = SCHEMA_VERSION
    timestamp_utc: str
    monotonic_ns: int
    name: str
    details: dict[str, Any] = Field(default_factory=dict)


class Stamp(Model):
    start_utc: str
    end_utc: str
    midpoint_utc: str
    start_unix_ns: int
    end_unix_ns: int
    start_monotonic_ns: int
    end_monotonic_ns: int
    midpoint_monotonic_ns: int
    duration_seconds: float = Field(ge=0)


class Counters(Model):
    rx_bytes: int | None = Field(default=None, ge=0)
    tx_bytes: int | None = Field(default=None, ge=0)
    rx_packets: int | None = Field(default=None, ge=0)
    tx_packets: int | None = Field(default=None, ge=0)
    rx_errors: int | None = Field(default=None, ge=0)
    tx_errors: int | None = Field(default=None, ge=0)
    rx_dropped: int | None = Field(default=None, ge=0)
    tx_dropped: int | None = Field(default=None, ge=0)


class Observation(Model):
    schema_version: str = SCHEMA_VERSION
    run_id: str
    session_id: str
    topology_id: str
    sample_id: str
    round_seq: int = Field(ge=0)
    node_id: str
    node_name: str
    timing: Stamp
    status: Literal["ok", "error", "missing"]
    error: str | None = None


class NodeSample(Observation):
    command: str
    namespace: str | None
    links: list[dict[str, Any]] | None
    raw_output: str


class PortSample(Observation):
    node_sample_id: str
    port_id: str
    ifname: str
    link_id: str | None
    peer_port_id: str | None
    outgoing_edge_id: str | None
    ifindex: int | None
    namespace: str | None
    mac: str | None
    admin_up: bool | None
    operstate: str | None
    mtu: int | None
    counters: Counters | None
    counter_epoch: int = Field(ge=0)
    delta_status: Literal[
        "first_sample",
        "ok",
        "identity_changed",
        "counter_reset",
        "after_gap",
        "missing",
        "partial_counters",
        "invalid_time",
    ]
    deltas: Counters | None
    delta_seconds: float | None
    rx_bps: float | None = Field(ge=0)
    tx_bps: float | None = Field(ge=0)
    previous_sample_id: str | None
    delta_interval_start_utc: str | None
    delta_interval_end_utc: str | None
    wall_clock_step_seconds: float | None


class ControlSample(Observation):
    command: str
    igp: str
    routes: list[dict[str, Any]] | None
    addresses: list[dict[str, Any]] | None = None
    neighbors: list[dict[str, Any]] | None
    neighbor_output: str | None
    raw_output: str


class ProbeSample(Observation):
    command: str
    destination_node_id: str
    destination_ip: str
    stats: dict[str, Any] | None
    raw_output: str


class RoundSample(Model):
    schema_version: str = SCHEMA_VERSION
    run_id: str
    kind: Literal["ports", "control", "probe"]
    round_seq: int
    scheduled_start_utc: str
    actual_start_utc: str
    actual_end_utc: str
    period_seconds: float
    duration_seconds: float
    start_lateness_seconds: float
    skipped_periods_after: int
    node_count: int
    error_count: int


class TrafficSample(Model):
    schema_version: str = SCHEMA_VERSION
    run_id: str
    session_id: str
    topology_id: str
    sample_id: str
    flow_id: str
    source_node_id: str
    destination_node_id: str
    start_utc: str
    end_utc: str
    protocol: str
    offered_bps: float
    sender_duration_seconds: float
    receiver_duration_seconds: float
    sent_bps: float
    received_bps: float
    receiver_loss_percent: float
    receiver_intervals: list[dict[str, Any]]
    raw_client_path: str
    raw_server_path: str


class Window(Model):
    schema_version: str = SCHEMA_VERSION
    window_id: str
    state: Literal["normal", "transition", "fault", "unknown"]
    start_utc: str
    end_utc: str
    root_causes: list[dict[str, Any]] = Field(default_factory=list)


class SampleLabel(Model):
    schema_version: str = SCHEMA_VERSION
    sample_id: str
    record_type: str
    state: Literal["normal", "transition", "fault", "unknown"]
    window_id: str | None
    interval_start_utc: str
    interval_end_utc: str
    delta_window_id: str | None = None
    delta_state: Literal["normal", "transition", "fault", "unknown"] | None = None


RECORD_MODELS = {
    "topology": Topology,
    "manifest": Manifest,
    "events": Event,
    "node_samples": NodeSample,
    "ports": PortSample,
    "control": ControlSample,
    "probes": ProbeSample,
    "rounds": RoundSample,
    "traffic": TrafficSample,
    "windows": Window,
    "sample_labels": SampleLabel,
}

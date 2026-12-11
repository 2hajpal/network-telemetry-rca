"""Stable graph IDs from NIKA's declared inventory; no device-name constants."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict

from . import SCHEMA_VERSION
from .models import Topology


def build_graph(inventory: dict, identities: dict, terminations: list, scenario: str):
    addresses = {}
    metadata = {}
    for node in inventory.get("nodes", []):
        for port in node.get("interfaces", []):
            addresses[(node["device"], port["name"])] = port.get("address")
    for host in inventory.get("hosts", []):
        addresses[(host["host"], host["host_iface"])] = host.get("address")
    for link in inventory.get("links", []):
        pair = tuple(
            sorted(
                f"{link[k]['device']}:{link[k]['iface']}"
                for k in ("endpoint_a", "endpoint_b")
            )
        )
        metadata[pair] = link
    nodes = [
        {"node_id": "node/" + name, "name": name, **identity}
        for name, identity in sorted(identities.items())
    ]
    links, ports, edges = [], [], []
    assigned = set()
    for source_id, endpoints in sorted(terminations, key=lambda item: sorted(item[1])):
        if len(endpoints) != 2:
            raise ValueError(
                "Collector v1 requires point-to-point links; collision domain: "
                + source_id
            )
        a, b = sorted(endpoints)
        pair = (a, b)
        link_id = "link/" + a + "--" + b
        kinds = []
        for endpoint in pair:
            node, iface = endpoint.split(":", 1)
            if node not in identities:
                raise ValueError("Undeclared endpoint: " + endpoint)
            if endpoint in assigned:
                raise ValueError(
                    "An interface is assigned to multiple links: " + endpoint
                )
            assigned.add(endpoint)
            kinds.append(identities[node]["role"])
            peer = b if endpoint == a else a
            port_id = "port/" + node + "/" + iface
            peer_node, peer_iface = peer.split(":", 1)
            edge_id = "edge/" + endpoint + "->" + peer
            ports.append(
                {
                    "port_id": port_id,
                    "node_id": "node/" + node,
                    "node_name": node,
                    "ifname": iface,
                    "link_id": link_id,
                    "address": addresses.get((node, iface)),
                    "peer_port_id": "port/" + peer_node + "/" + peer_iface,
                    "outgoing_edge_id": edge_id,
                }
            )
            edges.append(
                {
                    "edge_id": edge_id,
                    "link_id": link_id,
                    "source_node_id": "node/" + node,
                    "target_node_id": "node/" + peer_node,
                    "tx_port_id": port_id,
                    "rx_port_id": "port/" + peer_node + "/" + peer_iface,
                }
            )
        source = metadata.get(pair, {})
        links.append(
            {
                "link_id": link_id,
                "source_link_id": source_id,
                "kind": "isp" if kinds == ["router", "router"] else "access",
                "endpoints": list(pair),
                "metric": source.get("metric"),
                "enforced_capacity_bps": None,
            }
        )
    graph = {
        "schema_version": SCHEMA_VERSION,
        "scenario": scenario,
        "topology_name": inventory.get("topology_name"),
        "igp": inventory.get("igp"),
        "nodes": nodes,
        "links": links,
        "ports": sorted(ports, key=lambda p: p["port_id"]),
        "directed_edges": sorted(edges, key=lambda e: e["edge_id"]),
    }
    canonical = json.dumps(graph, sort_keys=True, separators=(",", ":")).encode()
    graph["topology_id"] = "sha256:" + hashlib.sha256(canonical).hexdigest()
    return Topology(**graph).model_dump(mode="json")


def from_session(runtime, meta):
    from nika.problems.rca.inventory import iter_link_termination_points

    net = runtime._net_env
    inventory = getattr(net, "inventory", None)
    if not isinstance(inventory, dict) or not inventory.get("nodes"):
        raise ValueError(
            "Collector v1 supports NIKA ISP inventory; no topology was inferred from names."
        )
    identities = (meta.get("metadata") or {}).get("machine_identities")
    if not identities:
        raise ValueError("Persisted machine identities are required")
    return build_graph(
        inventory, identities, iter_link_termination_points(net), meta["scenario_name"]
    )


def index_ports(graph):
    result = defaultdict(dict)
    for port in graph["ports"]:
        result[port["node_name"]][port["ifname"]] = port
    return dict(result)

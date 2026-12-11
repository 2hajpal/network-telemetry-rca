def validate_owner(meta, planned, config):
    prefix = config.scenario.name + "__" + planned["instance_tag"] + "-"
    if (
        meta.get("session_id") != planned["session_id"]
        or meta.get("scenario_name") != config.scenario.name
        or meta.get("backend") != config.scenario.backend
        or not meta.get("lab_name", "").startswith(prefix)
    ):
        raise RuntimeError(
            "Refusing cleanup of a session whose ownership does not match this attempt"
        )


def trace_path(collector, source, destination):
    ports = {(p["node_name"], p["ifname"]): p for p in collector.graph["ports"]}
    by_id = {p["port_id"]: p for p in collector.graph["ports"]}
    dest_ports = [p for p in collector.graph["ports"] if p["node_name"] == destination]
    if len(dest_ports) != 1:
        raise ValueError("Destination has an ambiguous data-plane address")
    dst_ip = dest_ports[0]["address"].split("/")[0]
    node, seen, path = source, set(), []
    while node != destination:
        if node in seen or len(seen) > len(collector.graph["nodes"]):
            raise RuntimeError("Forwarding loop in observed path")
        seen.add(node)
        raw = collector.runtime.exec(node, "ip -j route get " + dst_ip)
        import json

        entries = json.loads(raw)
        if len(entries) != 1 or entries[0].get("type") in {
            "unreachable",
            "blackhole",
            "prohibit",
        }:
            raise RuntimeError("No usable route on " + node + ": " + raw)
        route = entries[0]
        port = ports.get((node, route.get("dev")))
        if not port:
            raise RuntimeError("Route uses an undeclared interface on " + node)
        peer = by_id[port["peer_port_id"]]
        if route.get("gateway") and route["gateway"] != peer["address"].split("/")[0]:
            raise RuntimeError("Next-hop IP differs from the declared peer")
        path.append(
            {
                "node": node,
                "route": route,
                "outgoing_edge_id": port["outgoing_edge_id"],
                "link_id": port["link_id"],
                "peer": peer["node_name"],
            }
        )
        node = peer["node_name"]
    return path

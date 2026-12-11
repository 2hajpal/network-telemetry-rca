"""Apply and verify one fault on the target on the observed normal path."""

from ops import execute, put_bytes, put_json, stabilize_isis_attachment
from routing_restore import IspFaultProxy

from common import BASE, stamp
from flap_gate_agent import ISIS_LEVEL2_MAC
from plan import runtime_router


def materialize(graph, case, path):
    fault = case["fault"]
    profile = case["profile"]
    if fault == "normal":
        return None
    if fault == "cpu_overload":
        node = runtime_router(profile["router_id"])
        if node not in {hop["node"] for hop in path}:
            raise ValueError("CPU target is outside the observed route")
        return dict(kind="node", original_id=profile["router_id"], node=node, node_id="node/" + node)
    a, b = map(runtime_router, profile["link_direction"])
    hop, = [h for h in path if (h["node"], h["peer"]) == (a, b)]
    ports = {p["port_id"]: p for p in graph["ports"]}
    port, = [p for p in ports.values() if p["outgoing_edge_id"] == hop["outgoing_edge_id"]]
    peer = ports[port["peer_port_id"]]
    return dict(kind="link", original_id=profile["link_id"], original_direction=profile["link_direction"],
                link_id=hop["link_id"], directional_edge_id=hop["outgoing_edge_id"],
                host_name=a, intf_name=port["ifname"], peer_name=b, peer_intf=peer["ifname"])


def flap_schedule(config, start):
    offset = start
    while offset + config["down_s"] <= config["stable_at_s"]:
        yield offset, "down"
        yield offset + config["down_s"], "up"
        offset += config["down_s"] + config["up_s"]


class Fault:
    def __init__(self, runtime, case, target, event):
        self.runtime, self.kind, self.target, self.event = runtime, case["fault"], target, event
        self.severity = case["severity"]["parameters"]
        self.pairs = [] if not target or target["kind"] != "link" else [
            (target["host_name"], target["intf_name"]), (target["peer_name"], target["peer_intf"]),
        ]
        self.proxy = self.container = None
        self.gate_nodes = []

    def prepare(self, action):
        if self.kind == "link_packet_corruption":
            self.proxy = IspFaultProxy(self.runtime)
            self.proxy_state = self.proxy.insert(*self.pairs[0])
            self.proxy_container = self.proxy._client.containers.get(self.proxy_state.proxy_id)
            self.event("proxy_isis_attachment", report=stabilize_isis_attachment(self.runtime, self.target))
        if action["id"] == "wait_stable_up":
            for node, iface in self.pairs:
                container = self.runtime.get_container(node)
                execute(container, ["tc", "qdisc", "add", "dev", iface, "clsact"])
                put_bytes(container, "site51-flap-gate.py", (BASE / "flap_gate_agent.py").read_bytes())
                self.gate_nodes.append((node, iface, container))
            self.event("isis_gate_prepared", layer="level2_egress", destination_mac=ISIS_LEVEL2_MAC)
        if self.kind == "cpu_overload":
            self.container = self.runtime.get_container(self.target["node"])
            put_bytes(self.container, "site51_cpu.py", (BASE / "cpu_agent.py").read_bytes())
            self.cpu(0)

    def cpu(self, duty, stop=False):
        put_json(self.container, "site51-cpu.json", dict(duty=duty, stop=stop))
        return self.event("cpu_worker_request", duty=duty, stop=stop)

    def states(self):
        return [self.runtime.get_interface_operstate(node, iface) for node, iface in self.pairs]

    def physical(self, state, scheduled_ns):
        begin = stamp()
        for node, iface in self.pairs:
            self.runtime.set_interface_state(node, iface, state)
        actual = self.states()
        if actual != [state, state]:
            raise RuntimeError(f"Port state mismatch, expected {state}, read {actual}")
        mark = self.event("physical_link_state", started=begin, scheduled_ns=scheduled_ns,
                          state=state, observed_states=actual)
        return mark

    def qdisc(self):
        values = {iface: execute(self.proxy_container, ["tc", "-s", "qdisc", "show", "dev", iface])["output"]
                  for iface in ("eth0", "eth1")}
        return self.event("corruption_qdisc_readback", qdisc=values, port_states=self.states())

    def inject(self, scheduled_ns):
        if self.kind in {"link_down", "link_flap"}:
            return self.physical("down", scheduled_ns)
        if self.kind == "cpu_overload":
            return self.cpu(self.severity["worker_duty_fraction"])
        percent = self.severity["corruption_percent"]
        self.proxy.set_netem_corrupt(self.proxy_state, percent)
        result = self.qdisc()
        if not self.proxy.netem_corrupt_configured(self.proxy_state) or "netem" in result["qdisc"]["eth0"]:
            raise RuntimeError("Corruption qdisc was not installed only in the intended direction")
        if result["port_states"] != ["up", "up"]:
            raise RuntimeError("Corruption must preserve operational link state")
        return result

    def act(self, action, scheduled_ns):
        if action["id"] == "none":
            return self.event("no_action", scheduled_ns=scheduled_ns)
        if action["id"] == "restore_link":
            return self.physical("up", scheduled_ns)
        if action["id"] == "clear_corruption":
            self.qdisc()
            execute(self.proxy_container, ["tc", "qdisc", "del", "dev", "eth1", "root"])
            result = self.qdisc()
            if any("netem" in qdisc for qdisc in result["qdisc"].values()):
                raise RuntimeError("Corruption qdisc is still present after action")
            return result
        if action["id"] == "reduce_cpu_work":
            return self.cpu(self.severity["worker_duty_fraction"] * action["parameters"]["remaining_fraction"])
        raise ValueError(f"Unknown action {action['id']}")

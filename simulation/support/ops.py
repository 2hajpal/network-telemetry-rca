"""Operations are scoped to the two owned endpoints and selected proxy."""

import io
import json
import re
import tarfile
import time


def put_bytes(container, name, data):
    if "/" in name:
        raise ValueError("Archive member must be a simple file name")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        info.mode = 0o644
        tar.addfile(info, io.BytesIO(data))
    container.put_archive("/tmp", buf.getvalue())


def put_json(container, name, value):
    # Rename after upload so concurrent probes never see a partial JSON document.
    put_bytes(container, name + ".new", json.dumps(value).encode())
    execute(container, ["mv", "/tmp/" + name + ".new", "/tmp/" + name])


def execute(container, args):
    r = container.exec_run(args)
    row = {
        "args": args,
        "exit_code": r.exit_code,
        "output": r.output.decode(errors="replace"),
    }
    if r.exit_code:
        raise RuntimeError(row)
    return row


def vty(runtime, node, commands):
    row = execute(
        runtime.get_container(node),
        ["vtysh", *[a for c in commands for a in ["-c", c]]],
    )
    if (
        "% Unknown" in row["output"]
        or "% Ambiguous" in row["output"]
        or "% Command incomplete" in row["output"]
    ):
        raise RuntimeError(row)
    return row


def endpoint_pairs(target):
    return [
        (target["host_name"], target["intf_name"]),
        (target["peer_name"], target["peer_intf"]),
    ]


def canonical_mac(value):
    value = re.sub("[^0-9a-fA-F]", "", value).lower()
    if len(value) != 12:
        raise ValueError("Expected a six-byte Ethernet MAC/SNPA")
    return value


def interface_block(text, iface, isis=False):
    if isis:
        match = re.search(
            r"^\s*Interface: " + re.escape(iface) + r",.*?(?=^\s*Interface:|\Z)",
            text,
            re.M | re.S,
        )
    else:
        match = re.search(
            r"^interface " + re.escape(iface) + r"\s*\n(.*?)(?=^exit\s*$|^!\s*$|\Z)",
            text,
            re.M | re.S,
        )
    if not match:
        raise ValueError("FRR interface block missing: " + iface)
    return match.group(0)


def attachment_identity(runtime, node, iface):
    link = json.loads(
        execute(
            runtime.get_container(node), ["ip", "-j", "link", "show", "dev", iface]
        )["output"]
    )[0]
    raw = vty(runtime, node, ["show isis interface detail"])["output"]
    block = interface_block(raw, iface, isis=True)
    snpa = re.search(r"\bSNPA:\s*([0-9a-fA-F.]+)", block)
    if snpa is None:
        raise ValueError("IS-IS LAN circuit has no SNPA: " + node + ":" + iface)
    observed = {
        "node": node,
        "interface": iface,
        "ifindex": link["ifindex"],
        "linux_mac": link["address"],
        "isis_snpa": snpa.group(1),
        "linux_operstate": link.get("operstate"),
        "isis_interface": block,
        "observed_monotonic_ns": time.monotonic_ns(),
    }
    observed["matched"] = canonical_mac(observed["linux_mac"]) == canonical_mac(
        observed["isis_snpa"]
    )
    return observed


def stabilize_isis_attachment(runtime, target, timeout=15):
    """Refresh stale SNPA and restore the exact pre-measurement IS-IS options.

    Removing interface membership deletes FRR circuit options as well. Reattach
    the existing process and replay the original interface IS-IS commands before
    checking addresses, full interface configuration and healthy routing.
    """
    pairs = endpoint_pairs(target)
    report = {
        "before": [],
        "reinitialized": False,
        "commands": [],
        "configuration_before": {},
        "configuration_after": {},
    }
    try:
        report["before"] = [
            attachment_identity(runtime, node, iface) for node, iface in pairs
        ]
        if all(x["matched"] for x in report["before"]):
            report["after"] = report["before"]
            return report
        configurations = {}
        for node, iface in pairs:
            block = interface_block(
                vty(runtime, node, ["show running-config"])["output"], iface
            )
            process = re.search(r"^\s*ip router isis (\S+)\s*$", block, re.M)
            if process is None:
                raise ValueError("Cannot safely identify the existing IS-IS process")
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            configurations[node] = {
                "process": process.group(1),
                "lines": set(lines),
                "circuit_commands": [
                    line for line in lines if line.startswith("isis ")
                ],
            }
            report["configuration_before"][node] = block
        for node, iface in pairs:
            report["commands"].append(
                vty(
                    runtime,
                    node,
                    [
                        "configure terminal",
                        "interface " + iface,
                        "no ip router isis " + configurations[node]["process"],
                    ],
                )
            )
        report["reinitialized"] = True
        for node, iface in pairs:
            saved = configurations[node]
            report["commands"].append(
                vty(
                    runtime,
                    node,
                    [
                        "configure terminal",
                        "interface " + iface,
                        "ip router isis " + saved["process"],
                        *saved["circuit_commands"],
                    ],
                )
            )
        deadline = time.monotonic() + timeout
        while True:
            after = [attachment_identity(runtime, node, iface) for node, iface in pairs]
            report["after"] = after
            if all(x["matched"] for x in after):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "IS-IS SNPA still differs from restored Linux MAC: " + repr(after)
                )
            time.sleep(0.2)
        differences = {}
        for node, iface in pairs:
            block = interface_block(
                vty(runtime, node, ["show running-config"])["output"], iface
            )
            report["configuration_after"][node] = block
            current = {line.strip() for line in block.splitlines() if line.strip()}
            original = configurations[node]["lines"]
            if current != original:
                differences[node] = {
                    "removed": sorted(original - current),
                    "added": sorted(current - original),
                }
        if differences:
            report["configuration_differences"] = differences
            raise RuntimeError(
                "IS-IS re-registration changed interface configuration: "
                + json.dumps(differences)
            )
        report["interface_configuration_preserved"] = True
        return report
    except Exception as error:
        # The caller persists partial before/after evidence before tearing down.
        error.attachment_report = report
        raise


def preparation_diagnostics(runtime, target):
    data = {}
    for node, iface in endpoint_pairs(target):
        data[node] = {}
        for name, args in [
            ("link", ["ip", "-j", "-s", "link", "show", "dev", iface]),
            ("isis_neighbors", ["vtysh", "-c", "show isis neighbor detail"]),
            ("isis_interface", ["vtysh", "-c", "show isis interface detail"]),
            ("running_config", ["vtysh", "-c", "show running-config"]),
            ("bfd_peers", ["vtysh", "-c", "show bfd peers json"]),
            ("zebra_interface", ["vtysh", "-c", "show interface " + iface + " json"]),
            ("frr_log", ["tail", "-n", "160", "/var/log/frr/frr.log"]),
        ]:
            try:
                r = runtime.get_container(node).exec_run(args)
                data[node][name] = {
                    "exit_code": r.exit_code,
                    "output": r.output.decode(errors="replace"),
                }
            except Exception as e:
                data[node][name] = {"error": repr(e)}
    return data


def bfd_commands(iface, params):
    return [
        "configure terminal",
        "bfd",
        "profile " + params["profile"],
        "transmit-interval " + str(params["transmit_ms"]),
        "receive-interval " + str(params["receive_ms"]),
        "detect-multiplier " + str(params["multiplier"]),
        "log-session-changes",
        "exit",
        "exit",
        "interface " + iface,
        "isis bfd profile " + params["profile"],
        "isis bfd",
    ]


def ingress_limit(case, config):
    return int(
        case["fault_parameters"]["rate_bps"]
        * config["action_parameters"]["pace_ingress"]["capacity_fraction"]
    )


def initialize_bfd(runtime, target):
    results = []
    for node, iface in endpoint_pairs(target):
        container = runtime.get_container(node)
        r = container.exec_run(["vtysh", "-d", "bfdd", "-c", "show bfd peers json"])
        if r.exit_code:
            results.append(
                execute(container, ["/usr/lib/frr/bfdd", "-d", "-A", "127.0.0.1"])
            )
        results.append(
            vty(
                runtime,
                node,
                ["configure terminal", "interface " + iface, "no isis bfd"],
            )
        )
        peers = json.loads(vty(runtime, node, ["show bfd peers json"])["output"])
        if peers:
            raise RuntimeError(
                "Fresh lab must have no active BFD peers before intervention"
            )
    return results


def fault_snapshot(controller, state):
    proxy = controller._client.containers.get(state.proxy_id)
    return {
        "proxy_id": state.proxy_id,
        "qdisc": json.loads(
            execute(proxy, ["tc", "-j", "-s", "qdisc", "show", "dev", "eth1"])["output"]
        ),
        "link": json.loads(
            execute(proxy, ["ip", "-j", "link", "show", "dev", "eth1"])["output"]
        ),
        "flap_running": controller.link_flap_running(state),
    }


def apply_action(
    runtime, target, controller, state, case, config, wait_avoiding, record=None
):
    action = case["action_id"]
    params = config["action_parameters"].get(action, {})
    commands = []
    details = {}
    if action == "none":
        return {"action_id": action, "verified": True, "commands": []}
    if action == "restore_capacity":
        controller.set_tbf(
            state,
            rate=str(params["rate_bps"]) + "bit",
            burst=params["burst"],
            limit=params["limit"],
        )
        snap = fault_snapshot(controller, state)
        if not any(
            q["kind"] == "tbf" and q["options"]["rate"] == params["rate_bps"] / 8
            for q in snap["qdisc"]
        ):
            raise RuntimeError("Capacity restoration did not match applied rate")
        details["proxy"] = snap
    elif action == "reroute_metric":
        for node, iface in endpoint_pairs(target):
            commands.append(
                vty(
                    runtime,
                    node,
                    [
                        "configure terminal",
                        "interface " + iface,
                        "isis metric " + str(params["metric"]),
                    ],
                )
            )
        details["path_after"] = wait_avoiding()
    elif action == "pace_ingress":
        limit = ingress_limit(case, config)
        put_json(
            runtime.get_container(case["source"]),
            "ndt-rate-limit.json",
            {"max_bps": limit},
        )
        details.update(
            max_bps=limit,
            original_demand_unchanged=True,
            mechanism="sender admission/pacing limit; not increased link capacity",
        )
    elif action == "shutdown_reroute":
        for node, iface in endpoint_pairs(target):
            container = runtime.get_container(node)
            commands.append(
                execute(container, ["ip", "link", "set", "dev", iface, "down"])
            )
            link = json.loads(
                execute(container, ["ip", "-j", "link", "show", "dev", iface])["output"]
            )[0]
            if "UP" in link["flags"]:
                raise RuntimeError("Endpoint was not administratively shut down")
        details["path_after"] = wait_avoiding()
    elif action == "enable_bfd":
        for node, iface in endpoint_pairs(target):
            commands.append(vty(runtime, node, bfd_commands(iface, params)))
        if record:
            record("bfd_configured", commands=commands)
        from bfd_validation import verify_configuration

        details.update(verify_configuration(runtime, target, params))
    elif action == "fast_isis_reference":
        for node, iface in endpoint_pairs(target):
            commands.append(
                vty(
                    runtime,
                    node,
                    [
                        "configure terminal",
                        "interface " + iface,
                        "isis hello-interval " + str(params["hello_seconds"]),
                        "isis hello-multiplier " + str(params["multiplier"]),
                    ],
                )
            )
    else:
        raise ValueError("Unsupported action: " + action)
    # Physical fault continues: no action is allowed to stop a link-flap worker.
    if case["fault_type"] == "link_flap" and not controller.link_flap_running(state):
        raise RuntimeError("An intervention unexpectedly stopped the injected flap")
    return {
        "action_id": action,
        "role": case["role"],
        "verified": True,
        "commands": commands,
        **details,
    }

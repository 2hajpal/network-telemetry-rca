"""Apply the SITE51 IS-IS hold in the router's own network namespace."""

from pathlib import Path
import json
import subprocess
import sys
import time

ISIS_LEVEL2_MAC = "01:80:c2:00:00:15"
ISIS_GATE_PREF = "45101"
ISIS_GATE_COMMAND = '''
if [ "$2" = block ]; then
    tc filter add dev "$1" egress protocol all pref "$3" flower skip_hw dst_mac "$4" action drop
else
    tc -j -s filter show dev "$1" egress pref "$3"
    tc filter del dev "$1" egress protocol all pref "$3"
fi
tc -j filter show dev "$1" egress pref "$3"
'''


def isis_drop_rule(row):
    options = row.get("options", {})
    return (row.get("kind") == "flower" and options.get("keys", {}).get("dst_mac") == ISIS_LEVEL2_MAC
            and any(action.get("control_action", {}).get("type") == "drop" for action in options.get("actions", [])))


def set_gate(iface, allow):
    mode = "allow" if allow else "block"
    raw = subprocess.check_output(["sh", "-ceu", ISIS_GATE_COMMAND, "site51-isis-gate", iface,
                                  mode, ISIS_GATE_PREF, ISIS_LEVEL2_MAC], text=True)
    readings = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if any(isis_drop_rule(rule) for rule in readings[-1]) == allow:
        raise RuntimeError(f"IS-IS gate {mode} could not be verified on {iface}: {readings[-1]}")
    return readings[0] if allow else []


def stamp():
    return dict(monotonic_ns=time.monotonic_ns(), wall_ns=time.time_ns())


def run(config, output):
    iface = config["interface"]
    action_ns, end_ns = config["action_ns"], config["end_ns"]
    hold_ns = config["hold_s"] * 1_000_000_000
    operstate = Path("/sys/class/net") / iface / "operstate"
    with Path(output).open("w", buffering=1) as stream:
        def gate(allow, up_since_ns=None):
            started = stamp()
            previous = set_gate(iface, allow)
            row = dict(allowed=allow, started=started, completed=stamp(), up_since_ns=up_since_ns,
                       previous_filter_stats=previous)
            stream.write(json.dumps(row) + "\n")

        Path(output + ".ready").touch()
        while (remaining := action_ns - time.monotonic_ns()) > 0:
            time.sleep(min(0.1, remaining / 1e9))
        gate(False)
        allowed, up_since = False, None
        while (now := time.monotonic_ns()) < end_ns:
            if operstate.read_text().strip() == "up":
                if up_since is None:
                    up_since = now
                if not allowed and now - up_since >= hold_ns:
                    gate(True, up_since)
                    allowed = True
            else:
                up_since = None
                if allowed:
                    gate(False)
                    allowed = False
            time.sleep(0.05)
        if not allowed:
            raise RuntimeError("IS-IS gate remained closed at the end of the observation")


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2])

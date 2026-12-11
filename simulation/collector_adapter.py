"""Add container CPU readings to the existing per-node port poll."""

from ndt_collect.collector import Collector, PORT_COMMAND, parse_port_output
from ndt_collect.data import clock, stamp
from ndt_collect.models import NodeSample

MARKER = "__SITE51_CPU__"
CPU_COMMAND = (
    PORT_COMMAND + "; result=$?; echo " + MARKER + "; "
    "if [ -r /sys/fs/cgroup/cpu.max ]; then "
    "echo v2; cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/cpu.stat; "
    "elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then "
    "echo v1; cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/cpu/cpu.cfs_period_us "
    "/sys/fs/cgroup/cpuacct/cpuacct.usage /sys/fs/cgroup/cpu/cpu.stat; "
    "elif [ -r /sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us ]; then "
    "echo v1; cat /sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us "
    "/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us /sys/fs/cgroup/cpu,cpuacct/cpuacct.usage "
    "/sys/fs/cgroup/cpu,cpuacct/cpu.stat; fi; exit $result"
)


def cpu_counters(output):
    lines = [s.strip() for s in output.splitlines() if s.strip()]
    try:
        if lines[0] == "v2":
            quota, period = lines[1].split()
            stats = dict(row.split() for row in lines[2:])
            return dict(usage_ns=int(stats["usage_usec"]) * 1000,
                        throttled_ns=int(stats.get("throttled_usec", 0)) * 1000,
                        capacity_cores=float(quota) / float(period) if quota != "max" else None)
        if lines[0] == "v1":
            quota, period, used = map(int, lines[1:4])
            stats = dict(row.split() for row in lines[4:])
            return dict(usage_ns=used, throttled_ns=int(stats.get("throttled_time", 0)),
                        capacity_cores=quota / period if quota > 0 else None)
    except (IndexError, KeyError, ValueError, ZeroDivisionError):
        pass
    return None


class SiteCollector(Collector):
    def read_ports(self, node, seq):
        if node not in self.routers:
            return super().read_ports(node, seq)
        start, raw = clock(), ""
        namespace = links = error = cpu = None
        try:
            result = self.runtime.exec(node, CPU_COMMAND, timeout=self.config.command_timeout)
            raw, _, payload = result.partition(MARKER)
            namespace, links = parse_port_output(raw)
            cpu = cpu_counters(payload)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        end = clock()
        self.writer.append(
            "observations/site51_cpu.jsonl",
            dict(node_name=node, round_seq=seq, start_ns=start[1], end_ns=end[1], counters=cpu, error=error),
        )
        return NodeSample(
            **self.base(node, "ports", seq, stamp(start, end), "error" if error else "ok", error),
            command=PORT_COMMAND, namespace=namespace, links=links, raw_output=raw,
        )

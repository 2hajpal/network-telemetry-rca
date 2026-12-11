"""Counter epochs and rates using actual monotonic sample intervals."""

from __future__ import annotations

from .models import Counters, NodeSample, PortSample


def extract_counters(link):
    raw = link.get("stats64") or link.get("stats") or {}
    fields = {}
    for direction in ["rx", "tx"]:
        for name in ["bytes", "packets", "errors", "dropped"]:
            value = raw.get(direction, {}).get(name)
            fields[direction + "_" + name] = (
                value if isinstance(value, int) and value >= 0 else None
            )
    return Counters(**fields)


class PortTracker:
    def __init__(self, port_index):
        self.port_index = port_index
        self.previous = {}
        self.epochs = {}
        self.gaps = set()

    def process(self, sample: NodeSample):
        current = {
            row["ifname"]: row
            for row in sample.links or []
            if row.get("ifname") != "lo"
        }
        names = set(self.port_index.get(sample.node_name, {})) | set(current)
        names |= {iface for node, iface in self.previous if node == sample.node_name}
        output = []
        for iface in sorted(names):
            key = sample.node_name, iface
            link = current.get(iface)
            port = self.port_index.get(sample.node_name, {}).get(iface, {})
            prior = self.previous.get(key)
            epoch = self.epochs.get(key, 0)
            valid = sample.status == "ok" and link is not None
            counters = extract_counters(link) if valid else None
            status = (
                "ok" if valid else ("error" if sample.status != "ok" else "missing")
            )
            reason = "first_sample" if valid else "missing"
            delta = seconds = rx_bps = tx_bps = step = None
            old_id = old_start = interval_end = None
            if valid and prior is not None:
                identity = (sample.namespace, link.get("ifindex"), link.get("address"))
                old_identity = (prior.namespace, prior.ifindex, prior.mac)
                latest = counters.model_dump()
                previous = prior.counters.model_dump()
                reset = any(
                    v is not None and previous[k] is not None and v < previous[k]
                    for k, v in latest.items()
                )
                if identity != old_identity:
                    epoch += 1
                    reason = "identity_changed"
                elif reset:
                    epoch += 1
                    reason = "counter_reset"
                elif key in self.gaps:
                    reason = "after_gap"
                else:
                    seconds = (
                        sample.timing.midpoint_monotonic_ns
                        - prior.timing.midpoint_monotonic_ns
                    ) / 1e9
                    wall = (
                        sample.timing.start_unix_ns
                        + sample.timing.end_unix_ns
                        - prior.timing.start_unix_ns
                        - prior.timing.end_unix_ns
                    ) / 2e9
                    step = wall - seconds
                    if seconds <= 0:
                        reason, seconds = "invalid_time", None
                    else:
                        delta = Counters(
                            **{
                                k: v - previous[k]
                                if v is not None and previous[k] is not None
                                else None
                                for k, v in latest.items()
                            }
                        )
                        reason = (
                            "ok"
                            if all(v is not None for v in delta.model_dump().values())
                            else "partial_counters"
                        )
                        rx_bps = (
                            delta.rx_bytes * 8 / seconds
                            if delta.rx_bytes is not None
                            else None
                        )
                        tx_bps = (
                            delta.tx_bytes * 8 / seconds
                            if delta.tx_bytes is not None
                            else None
                        )
                        old_id, old_start = prior.sample_id, prior.timing.start_utc
                        interval_end = sample.timing.end_utc
            base = sample.model_dump(
                exclude={"command", "namespace", "links", "raw_output"}
            )
            base.update(
                sample_id=sample.sample_id + "/" + iface,
                status=status,
                error=sample.error
                if sample.status != "ok"
                else ("interface absent" if not valid else None),
            )
            row = PortSample(
                **base,
                node_sample_id=sample.sample_id,
                port_id=port.get("port_id", "port/" + sample.node_name + "/" + iface),
                ifname=iface,
                link_id=port.get("link_id"),
                peer_port_id=port.get("peer_port_id"),
                outgoing_edge_id=port.get("outgoing_edge_id"),
                ifindex=link.get("ifindex") if valid else None,
                namespace=sample.namespace if valid else None,
                mac=link.get("address") if valid else None,
                admin_up=("UP" in link.get("flags", [])) if valid else None,
                operstate=link.get("operstate") if valid else None,
                mtu=link.get("mtu") if valid else None,
                counters=counters,
                counter_epoch=epoch,
                delta_status=reason,
                deltas=delta,
                delta_seconds=seconds,
                rx_bps=rx_bps,
                tx_bps=tx_bps,
                previous_sample_id=old_id,
                delta_interval_start_utc=old_start,
                delta_interval_end_utc=interval_end,
                wall_clock_step_seconds=step,
            )
            if valid:
                self.previous[key] = row
                self.epochs[key] = epoch
                self.gaps.discard(key)
            else:
                self.gaps.add(key)
            output.append(row)
        return output

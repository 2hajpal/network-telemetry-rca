"""Project-only correction: dynamic ISIS FIB routes must remain FRR-owned."""

from dataclasses import replace
import json
import ipaddress
from concurrent.futures import ThreadPoolExecutor
import time

from nika.runtime.kathara.vde_proxy import KatharaVdeFaultProxy


def is_isis_route(row):
    return row.get("protocol") in ("isis", 187, "187")


class IspFaultProxy(KatharaVdeFaultProxy):
    """Do not replay captured ISIS routes as protocol-less kernel routes.

    NIKA's interface snapshot replays routes via `ip route replace` without a
    protocol attribute. This pins old FIB entries outside ISIS ownership.
    Addresses and genuinely static routes still use the original restoration.
    """

    def _restore_and_post(self, state):
        filtered = replace(
            state, routes=tuple(r for r in state.routes if not is_isis_route(r))
        )
        return super()._restore_and_post(filtered)


def verify_route_ownership(runtime, nodes, graph=None, timeout=30):
    from ops import execute

    with ThreadPoolExecutor(max_workers=min(12, len(nodes))) as pool:
        containers = dict(zip(nodes, pool.map(runtime.get_container, nodes)))
        prefixes = (
            {
                str(ipaddress.ip_network(p["address"], strict=False))
                for p in graph["ports"]
                if p["node_name"].startswith("pc_")
            }
            if graph
            else set()
        )
        deadline = time.monotonic() + timeout
        while True:
            tables = dict(
                zip(
                    nodes,
                    pool.map(
                        lambda n: json.loads(
                            execute(containers[n], ["ip", "-j", "-4", "route", "show"])[
                                "output"
                            ]
                        ),
                        nodes,
                    ),
                )
            )
            bad = {
                n: [
                    r
                    for r in rows
                    if r.get("dst") not in (None, "default")
                    and r.get("protocol") not in ("kernel", "isis", 2, 187, "2", "187")
                ]
                for n, rows in tables.items()
            }
            bad = {n: rows for n, rows in bad.items() if rows}
            missing = {
                n: sorted(prefixes - {r.get("dst") for r in rows})
                for n, rows in tables.items()
            }
            missing = {n: rows for n, rows in missing.items() if rows}
            if not bad and not missing:
                return {
                    "verified": True,
                    "expected_dynamic_protocol": "isis",
                    "observed_monotonic_ns": time.monotonic_ns(),
                    "required_host_prefixes": sorted(prefixes),
                    "routes": tables,
                }
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "ISIS routing ownership/coverage precondition failed: "
                    + json.dumps(
                        {"foreign_routes": bad, "missing_host_prefixes": missing}
                    )
                )
            time.sleep(0.2)
